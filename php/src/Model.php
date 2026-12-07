<?php
// Copyright (c) 2026 Nick Dinges. Licensed under the MIT License, see LICENSE.

declare(strict_types=1);

namespace FashionablyLate;

/** Process graph, data I/O and synthetic generator. */
final class Process
{
    public const STAGES = ['engineering', 'assignment', 'queue', 'manufacturing',
        'postprocessing', 'qa', 'docs', 'shipping'];
    public const ENG = 0, ASSIGN = 1, QUEUE = 2, MANUF = 3, POST = 4, QA = 5, DOCS = 6, SHIP = 7;
    public const N = 8;
    public const PROCESSES = ['SLS', 'MJF', 'FDM', 'METAL'];
    /** Stages whose duration depends strongly on the individual manufacturing partner. */
    public const PARTNER_STAGE = [false, false, true, true, false, false, false, false];

    /** Everything is sequential except QA and documentation/certificates, which run in parallel (→ maximum). */
    public static function total(array $d): float
    {
        return $d[0] + $d[1] + $d[2] + $d[3] + $d[4] + max($d[5], $d[6]) + $d[7];
    }

    public static function stageIndex(string $name): int
    {
        $i = array_search($name, self::STAGES, true);
        if ($i === false) {
            throw new \InvalidArgumentException("unknown stage \"$name\"");
        }
        return $i;
    }

    // ------------------------------------------------ synthetic ground truth

    private const TRUTH_MEDIAN = [
        //        eng assign queue manuf post qa docs ship
        'SLS' => [2, 1, 3, 2.0, 1.0, 1, 1.5, 3],
        'MJF' => [2, 1, 3, 1.5, 1.0, 1, 1.5, 3],
        'FDM' => [2, 1, 3, 1.0, 0.5, 1, 1.5, 3],
        'METAL' => [2, 1, 3, 5.0, 4.0, 1, 1.5, 3],
    ];
    private const TRUTH_LOAD_SLOPE = [0, 0, 1.5, 0.3, 0, 0, 0, 0];
    private const TRUTH_SIGMA = [0.5, 0.6, 0.5, 0.35, 0.45, 0.4, 0.7, 0.4];
    private const TRUTH_GAMMA = [0.1, 0.1, 0.4, 0.3, 0.25, 0.1, 0.05, 0.3];
    private const N_PARTNERS = 450;

    /** @return array<int, array{id:string,process:string,partner:string,load:float,d:float[]}> */
    public static function generate(int $n, int $seed): array
    {
        $rng = new Rng($seed);
        $ps = [];
        for ($k = 0; $k < self::N_PARTNERS; $k++) {
            $proc = self::PROCESSES[(int)floor($rng->float() * 4)];
            $uq = 0.4 * $rng->normal();
            $um = 0.25 * $rng->normal();
            $ps[] = [$proc, $uq, $um];
        }
        $cum = [];
        $acc = 0.0;
        for ($k = 0; $k < self::N_PARTNERS; $k++) {
            $acc += 1.0 / (($k + 1) ** 0.8);
            $cum[] = $acc;
        }
        $orders = [];
        for ($i = 0; $i < $n; $i++) {
            $u = $rng->float() * $acc;
            $k = 0;
            while ($cum[$k] < $u) {
                $k++;
            }
            [$proc, $uq, $um] = $ps[$k];
            $load = 0.1 + 0.85 * $rng->float();
            $z = $rng->normal();
            $d = [];
            for ($s = 0; $s < self::N; $s++) {
                $mu = log(self::TRUTH_MEDIAN[$proc][$s]) + self::TRUTH_LOAD_SLOPE[$s] * ($load - 0.5);
                if ($s === self::QUEUE) {
                    $mu += $uq;
                } elseif ($s === self::MANUF) {
                    $mu += $um;
                }
                $d[] = self::round4(exp($mu + self::TRUTH_GAMMA[$s] * $z + self::TRUTH_SIGMA[$s] * $rng->normal()));
            }
            $orders[] = ['id' => sprintf('A%05d', $i + 1), 'process' => $proc,
                'partner' => sprintf('P%03d', $k + 1), 'load' => self::round4($load), 'd' => $d];
        }
        return $orders;
    }

    private static function round4(float $x): float
    {
        return (float)sprintf('%.4F', $x);
    }

    public static function writeCsv(string $path, array $orders): void
    {
        $f = fopen($path, 'w') ?: throw new \RuntimeException("cannot write $path");
        fwrite($f, implode(',', array_merge(['order_id', 'process', 'partner', 'load'], self::STAGES)) . "\n");
        foreach ($orders as $o) {
            $row = [$o['id'], $o['process'], $o['partner'], sprintf('%.4F', $o['load'])];
            foreach ($o['d'] as $v) {
                $row[] = sprintf('%.4F', $v);
            }
            fwrite($f, implode(',', $row) . "\n");
        }
        fclose($f);
    }

    public static function readCsv(string $path): array
    {
        $f = @fopen($path, 'r') ?: throw new \RuntimeException("cannot read $path");
        fgetcsv($f, escape: '');
        $out = [];
        while (($r = fgetcsv($f, escape: '')) !== false) {
            if ($r === [null]) {
                continue;
            }
            $d = [];
            for ($s = 0; $s < self::N; $s++) {
                $d[] = (float)$r[4 + $s];
            }
            $out[] = ['id' => $r[0], 'process' => $r[1], 'partner' => $r[2], 'load' => (float)$r[3], 'd' => $d];
        }
        fclose($f);
        return $out;
    }
}

/**
 * log D_s = A[s][process] + B[s]·load + U[s][partner] + Γ[s]·z + Σ[s]·ε
 * z ~ N(0,1) shared by all stages of an order, ε ~ N(0,1) per stage.
 */
final class Model
{
    /** @var array<int, array<string,float>> */ public array $a = [];
    /** @var float[] */ public array $b = [];
    /** @var array<int, array<string,float>> */ public array $u = [];
    /** @var float[] */ public array $gamma = [];
    /** @var float[] */ public array $sigmaI = [];

    public function __construct(public readonly bool $usePartner, public readonly bool $useFactor)
    {
    }

    public function mu(int $s, string $process, string $partner, float $load): float
    {
        return ($this->a[$s][$process] ?? 0.0) + $this->b[$s] * $load + ($this->u[$s][$partner] ?? 0.0);
    }

    public static function fit(array $orders, bool $usePartner, bool $useFactor): self
    {
        $m = new self($usePartner, $useFactor);
        $n = count($orders);
        $res = array_fill(0, $n, array_fill(0, Process::N, 0.0));

        for ($s = 0; $s < Process::N; $s++) {
            // 1) baseline per process + shared load slope (within OLS)
            $sumL = $sumY = $cnt = [];
            $y = [];
            foreach ($orders as $i => $o) {
                $y[$i] = log(max($o['d'][$s], 1e-4));
                $p = $o['process'];
                $sumL[$p] = ($sumL[$p] ?? 0.0) + $o['load'];
                $sumY[$p] = ($sumY[$p] ?? 0.0) + $y[$i];
                $cnt[$p] = ($cnt[$p] ?? 0) + 1;
            }
            $sxy = $sxx = 0.0;
            foreach ($orders as $i => $o) {
                $p = $o['process'];
                $dl = $o['load'] - $sumL[$p] / $cnt[$p];
                $sxy += $dl * ($y[$i] - $sumY[$p] / $cnt[$p]);
                $sxx += $dl * $dl;
            }
            $m->b[$s] = $sxx > 0 ? $sxy / $sxx : 0.0;
            $m->a[$s] = [];
            foreach ($cnt as $p => $c) {
                $m->a[$s][$p] = ($sumY[$p] - $m->b[$s] * $sumL[$p]) / $c;
            }
            foreach ($orders as $i => $o) {
                $res[$i][$s] = $y[$i] - $m->a[$s][$o['process']] - $m->b[$s] * $o['load'];
            }

            // 2) partner effects with shrinkage (empirical Bayes, partial pooling)
            $m->u[$s] = [];
            if ($usePartner && Process::PARTNER_STAGE[$s]) {
                $sum = $nk = [];
                foreach ($orders as $i => $o) {
                    $p = $o['partner'];
                    $sum[$p] = ($sum[$p] ?? 0.0) + $res[$i][$s];
                    $nk[$p] = ($nk[$p] ?? 0) + 1;
                }
                $ssw = 0.0;
                foreach ($orders as $i => $o) {
                    $d = $res[$i][$s] - $sum[$o['partner']] / $nk[$o['partner']];
                    $ssw += $d * $d;
                }
                $k = (float)count($nk);
                $sigW2 = $ssw / max($n - $k, 1.0);
                $mm2 = $inv = 0.0;
                foreach ($nk as $p => $c) {
                    $mk = $sum[$p] / $c;
                    $mm2 += $mk * $mk;
                    $inv += 1.0 / $c;
                }
                $tau2 = max($mm2 / $k - $sigW2 * $inv / $k, 1e-6);
                foreach ($nk as $p => $c) {
                    $m->u[$s][(string)$p] = ($sum[$p] / $c) * $tau2 / ($tau2 + $sigW2 / $c);
                }
                foreach ($orders as $i => $o) {
                    $res[$i][$s] -= $m->u[$s][$o['partner']];
                }
            }
        }

        // 3) spread per stage and one-factor model for the correlation
        $sd = [];
        for ($s = 0; $s < Process::N; $s++) {
            $q = 0.0;
            foreach ($res as $r) {
                $q += $r[$s] * $r[$s];
            }
            $sd[$s] = sqrt($q / $n);
        }
        $corr = [];
        for ($s = 0; $s < Process::N; $s++) {
            for ($t = 0; $t < Process::N; $t++) {
                $c = 0.0;
                foreach ($res as $r) {
                    $c += $r[$s] * $r[$t];
                }
                $corr[$s][$t] = $c / $n / ($sd[$s] * $sd[$t]);
            }
        }
        for ($s = 0; $s < Process::N; $s++) {
            $l2 = 0.0;
            if ($useFactor) {
                // Spearman: c_st = l_s·l_t ⇒ l_s² = Σ_{t≠u} c_st·c_su / Σ_{t≠u} c_tu (t,u ≠ s)
                $rowSum = $rowSq = $den = 0.0;
                for ($t = 0; $t < Process::N; $t++) {
                    if ($t === $s) {
                        continue;
                    }
                    $rowSum += $corr[$s][$t];
                    $rowSq += $corr[$s][$t] ** 2;
                    for ($u = 0; $u < Process::N; $u++) {
                        if ($u !== $s && $u !== $t) {
                            $den += $corr[$t][$u];
                        }
                    }
                }
                if ($den > 0) {
                    $l2 = min(max(($rowSum * $rowSum - $rowSq) / $den, 0.0), 0.95);
                }
            }
            $m->gamma[$s] = sqrt($l2) * $sd[$s];
            $m->sigmaI[$s] = sqrt(1.0 - $l2) * $sd[$s];
        }
        return $m;
    }

    /**
     * Draws n total lead times from order start. Completed stages ($done) shift the
     * posterior of the common shock; running stages ($running) are drawn truncated
     * and weighted by likelihood weighting.
     *
     * @param array<int,float> $done    stage => actual duration
     * @param array<int,float> $running stage => days elapsed so far
     */
    public function simulate(string $process, string $partner, float $load, array $done, array $running,
                             int $n, Rng $rng): Dist
    {
        $mu = [];
        for ($s = 0; $s < Process::N; $s++) {
            $mu[$s] = $this->mu($s, $process, $partner, $load);
        }
        $prec = 1.0;
        $num = 0.0;
        foreach ($done as $s => $d) {
            if ($this->sigmaI[$s] > 0) {
                $r = log(max($d, 1e-4)) - $mu[$s];
                $v = $this->sigmaI[$s] ** 2;
                $prec += $this->gamma[$s] ** 2 / $v;
                $num += $this->gamma[$s] * $r / $v;
            }
        }
        $zMean = $num / $prec;
        $zSd = 1.0 / sqrt($prec);

        $x = [];
        $w = [];
        for ($i = 0; $i < $n; $i++) {
            $z = $zMean + $zSd * $rng->normal();
            $wt = 1.0;
            $d = [];
            for ($s = 0; $s < Process::N; $s++) {
                $loc = $mu[$s] + $this->gamma[$s] * $z;
                if (isset($done[$s])) {
                    $d[$s] = $done[$s];
                } elseif (isset($running[$s])) {
                    $t = $running[$s];
                    $a = (log(max($t, 1e-4)) - $loc) / $this->sigmaI[$s];
                    $wt *= Stats::normTail($a);
                    $d[$s] = max(exp($loc + $this->sigmaI[$s] * Stats::truncNormalAbove($a, $rng)), $t);
                } else {
                    $d[$s] = exp($loc + $this->sigmaI[$s] * $rng->normal());
                }
            }
            $x[] = Process::total($d);
            $w[] = $wt;
        }
        return new Dist($x, $w);
    }

    /** Newsvendor quantile q* = c_late / (c_late + c_early). */
    public static function commitQuantile(float $costLate, float $costEarly): float
    {
        return $costLate / ($costLate + $costEarly);
    }
}

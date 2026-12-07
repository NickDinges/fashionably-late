<?php
// Copyright (c) 2026 Nick Dinges. Licensed under the MIT License, see LICENSE.

declare(strict_types=1);

namespace FashionablyLate;

require __DIR__ . '/src/Rng.php';
require __DIR__ . '/src/Stats.php';
require __DIR__ . '/src/Model.php';

const USAGE = <<<TXT
Fashionably Late – delivery date estimator (PHP)
Copyright (c) 2026 Nick Dinges – MIT License

  gen       --n 5000 --seed 42 --out orders.csv
  backtest  --data orders.csv [--samples 2000] [--seed 7]
  predict   --data orders.csv --process SLS --partner P017 --load 0.7
            [--w 14] [--done engineering=2.1,assignment=0.8]
            [--running queue=3] [--cost-late 4 --cost-early 1]
            [--model full|partner|naive] [--n 20000] [--seed 1]

TXT;

const VARIANTS = ['naive' => [false, false], 'partner' => [true, false], 'full' => [true, true]];

function parseArgs(array $a): array
{
    $out = [];
    for ($i = 0; $i < count($a); $i += 2) {
        if (!str_starts_with($a[$i], '--') || !isset($a[$i + 1])) {
            throw new \InvalidArgumentException("expected argument: --name value (at \"{$a[$i]}\")");
        }
        $out[substr($a[$i], 2)] = $a[$i + 1];
    }
    return $out;
}

function num(array $a, string $k, float $def): float
{
    if (!isset($a[$k])) {
        return $def;
    }
    if (!is_numeric($a[$k])) {
        throw new \InvalidArgumentException("--$k is not a number");
    }
    return (float)$a[$k];
}

function cmdGen(array $a): void
{
    $orders = Process::generate((int)num($a, 'n', 5000), (int)num($a, 'seed', 42));
    $out = $a['out'] ?? 'orders.csv';
    Process::writeCsv($out, $orders);
    printf("wrote %d orders to %s\n", count($orders), $out);
}

function cmdBacktest(array $a): void
{
    $orders = Process::readCsv($a['data'] ?? 'orders.csv');
    $train = $test = [];
    foreach ($orders as $i => $o) {
        if ($i % 5 === 0) {
            $test[] = $o;
        } else {
            $train[] = $o;
        }
    }
    $ns = (int)num($a, 'samples', 2000);
    $seed = (int)num($a, 'seed', 7);
    $levels = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95];
    printf("Backtest: %d training orders, %d test orders, %d samples per forecast\n\n", count($train), count($test), $ns);

    $results = [];
    $full = null;
    foreach (VARIANTS as $name => [$up, $uf]) {
        $m = Model::fit($train, $up, $uf);
        if ($name === 'full') {
            $full = $m;
        }
        $rng = new Rng($seed);
        $r = ['cov' => array_fill(0, count($levels), 0.0), 'crps' => 0.0, 'pin80' => 0.0, 'mean80' => 0.0, 'mean95' => 0.0];
        foreach ($test as $o) {
            $d = $m->simulate($o['process'], $o['partner'], $o['load'], [], [], $ns, $rng);
            $y = Process::total($o['d']);
            foreach ($levels as $j => $q) {
                if ($y <= $d->quantile($q)) {
                    $r['cov'][$j]++;
                }
            }
            $r['crps'] += $d->crps($y);
            $r['pin80'] += Stats::pinball($y, $d->quantile(0.8), 0.8);
            $r['mean80'] += $d->quantile(0.8);
            $r['mean95'] += $d->quantile(0.95);
        }
        $nt = count($test);
        $r['cov'] = array_map(fn($c) => $c / $nt, $r['cov']);
        foreach (['crps', 'pin80', 'mean80', 'mean95'] as $k) {
            $r[$k] /= $nt;
        }
        $results[] = $r;
    }

    echo "Estimated share of variance explained by the common shock (l²):\n";
    foreach (Process::STAGES as $s => $name) {
        $g = $full->gamma[$s];
        $si = $full->sigmaI[$s];
        printf("  %-15s %.2f\n", $name, $g * $g / ($g * $g + $si * $si));
    }
    echo "\nCalibration: share of test orders with actual duration ≤ forecast quantile\n";
    printf("  Target%7s  %8s  %7s\n", 'naive', 'partner', 'full');
    foreach ($levels as $j => $q) {
        printf("  %3.0f%%  %6.1f%%  %7.1f%%  %6.1f%%\n", $q * 100,
            $results[0]['cov'][$j] * 100, $results[1]['cov'][$j] * 100, $results[2]['cov'][$j] * 100);
    }
    printf("\n  %-28s %7s  %8s  %7s\n", 'Scores (lower is better)', 'naive', 'partner', 'full');
    foreach (['CRPS (days)' => 'crps', 'Pinball loss P80 (days)' => 'pin80',
                 'Mean P80 commitment (days)' => 'mean80', 'Mean P95 commitment (days)' => 'mean95'] as $label => $k) {
        printf("  %-28s %7.3f  %8.3f  %7.3f\n", $label, $results[0][$k], $results[1][$k], $results[2][$k]);
    }
}

/** @return array<int,float> */
function parseStageMap(string $s): array
{
    $out = [];
    if ($s === '') {
        return $out;
    }
    foreach (explode(',', $s) as $kv) {
        $parts = explode('=', $kv, 2);
        if (count($parts) !== 2 || !is_numeric(trim($parts[1]))) {
            throw new \InvalidArgumentException("expected stage=days, got \"$kv\"");
        }
        $out[Process::stageIndex(trim($parts[0]))] = (float)trim($parts[1]);
    }
    return $out;
}

function cmdPredict(array $a): void
{
    $orders = Process::readCsv($a['data'] ?? 'orders.csv');
    $variant = $a['model'] ?? 'full';
    if (!isset(VARIANTS[$variant])) {
        throw new \InvalidArgumentException('--model must be full, partner or naive');
    }
    $process = strtoupper($a['process'] ?? 'SLS');
    if (!in_array($process, Process::PROCESSES, true)) {
        throw new \InvalidArgumentException('--process must be one of ' . implode(', ', Process::PROCESSES));
    }
    $partner = $a['partner'] ?? '';
    $load = num($a, 'load', 0.5);
    $done = parseStageMap($a['done'] ?? '');
    $running = parseStageMap($a['running'] ?? '');
    foreach ($running as $s => $_) {
        if (isset($done[$s])) {
            throw new \InvalidArgumentException('stage ' . Process::STAGES[$s] . ' is both done and running');
        }
    }

    [$up, $uf] = VARIANTS[$variant];
    $m = Model::fit($orders, $up, $uf);
    $d = $m->simulate($process, $partner, $load, $done, $running, (int)num($a, 'n', 20000), new Rng((int)num($a, 'seed', 1)));

    $pLabel = $partner;
    if ($up && !isset($m->u[Process::QUEUE][$partner])) {
        $pLabel .= ' (unknown → process average)';
    }
    printf("Order: %s at %s, load %.2f, model %s\n", $process, $pLabel, $load, $variant);
    $parts = [];
    for ($s = 0; $s < Process::N; $s++) {
        if (isset($done[$s])) {
            $parts[] = sprintf('%s done (%g d)', Process::STAGES[$s], $done[$s]);
        } elseif (isset($running[$s])) {
            $parts[] = sprintf('%s running for %g d', Process::STAGES[$s], $running[$s]);
        }
    }
    printf("Progress: %s\n", $parts ? implode(', ', $parts) : 'not started yet');
    printf("Samples: %d (effective %.0f)\n", count($d->x), $d->ess);
    if ($d->ess < 1000) {
        echo "Note: few effective samples – this order is an outlier, increase --n\n";
    }
    echo "\n";

    if (isset($a['w'])) {
        $w = num($a, 'w', 0);
        printf("P(done within %g days) = %.1f %%\n", $w, $d->cdf($w) * 100);
    }
    printf("P50 = %.1f   P80 = %.1f   P90 = %.1f   P95 = %.1f days\n",
        $d->quantile(0.5), $d->quantile(0.8), $d->quantile(0.9), $d->quantile(0.95));
    $cl = num($a, 'cost-late', 4);
    $ce = num($a, 'cost-early', 1);
    $qs = Model::commitQuantile($cl, $ce);
    printf("Commitment (q* = %.2f at cost late %g : early %g): %.1f days\n\n", $qs, $cl, $ce, $d->quantile($qs));

    echo "Delivery probability by day:\n";
    $lo = floor($d->quantile(0.02));
    $hi = ceil($d->quantile(0.99));
    $step = max(1.0, ceil(($hi - $lo) / 12));
    for ($w = $lo; $w <= $hi; $w += $step) {
        $p = $d->cdf($w);
        printf("  ≤ %3.0f days  %5.1f %%  %s\n", $w, $p * 100, str_repeat('█', (int)round($p * 30)));
    }
}

try {
    $cmd = $argv[1] ?? '';
    $args = parseArgs(array_slice($argv, 2));
    match ($cmd) {
        'gen' => cmdGen($args),
        'backtest' => cmdBacktest($args),
        'predict' => cmdPredict($args),
        default => throw new \InvalidArgumentException($cmd === '' ? 'no command given' : "unknown command \"$cmd\""),
    };
} catch (\Throwable $e) {
    fwrite(STDERR, 'Error: ' . $e->getMessage() . "\n" . USAGE);
    exit(1);
}

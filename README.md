# Fashionably Late

*Know exactly how late you'll be, before you promise anything.*

Fashionably Late is a small program that answers one question:
**"When will this order be delivered?"** It doesn't give a single date. It tells you how
likely each possible date is.

This document assumes no prior knowledge beyond school mathematics. Technical terms are
explained the first time they appear, and there is a glossary at the end.

---

## 1. The problem

A company has parts made by outside workshops, which we call **partners**. Every order goes
through several steps, called **stages**: someone prepares the design, a partner is chosen,
the order waits in the partner's queue, the part is made, finished, checked and shipped.

A customer asks: *"When will I get my part?"*

The honest answer is: *"We don't know exactly."* Every stage takes a little more or a little
less time than usual. Sometimes a machine breaks down, sometimes the partner is very busy.
A single date such as "on the 14th" is a guess that sounds more certain than it is.

A better answer sounds like a weather forecast:

> "Delivery within 14 days: 38 % likely.
> Within 20 days: 79 % likely.
> Within 26 days: 95 % likely."

That is exactly what Fashionably Late calculates.

---

## 2. The idea in five steps

### Step 1: Learn from the past

The program reads a table of past orders. For each order it knows which manufacturing
process was used, which partner made it, how busy that partner was, and how long each
stage took.

From this it learns, for example: *"At a typical partner, the SLS printing stage usually
takes about 2 days. Sometimes 1, rarely 5."*

### Step 2: Describe each stage as a range, not a number

For every stage the program stores a typical duration and how much it varies. Durations
behave in a lopsided way. A stage can't take less than zero days, but it can occasionally
take much longer than usual. This lopsided shape is called a **log-normal distribution**:
if you take the logarithm of the durations, they follow the familiar bell curve (the
**normal distribution**) from school.

### Step 3: Play through the order many times (Monte Carlo)

Now comes the central trick. The program plays through the order **20,000 times** on the
computer, like rolling dice. In every round it randomly picks a plausible duration for each
stage and adds them up. In one round the queue is short and shipping is slow. In the next
round everything goes smoothly. In a third, everything goes wrong.

At the end there are 20,000 possible total durations. To answer *"How likely is delivery
within 14 days?"* the program simply counts: if 7,500 of the 20,000 rounds finished within
14 days, the probability is 7,500 / 20,000 = 37.5 %.

This method is called **Monte Carlo simulation**, after the casino. It is simple, robust
and easy to check.

### Step 4: Bad luck rarely comes alone

A naive approach treats every stage as independent of the others, like separate coin
tosses. Reality is different. If a partner is overloaded, the order waits longer in the
queue, *and* production is slower, *and* the shipment leaves later. A holiday week
delays everything at once.

The program therefore models a hidden **"good week / bad week" factor** for each order,
called the **common shock**. In a bad week, *all* stages tend to take longer. The program
measures how strongly each stage reacts to this factor, from the past data.

Why does this matter? Without the common shock, the program is too optimistic about bad
cases. In our test (section 4), a promise that was supposed to hold in 95 % of cases held
only in 90 %. With the common shock it held in 94 %.

### Step 5: Trust small numbers less

Some partners have made 300 orders for us, others only 3. If a partner with 3 orders was
fast every time, that could be luck.

The program handles this like a sensible person reading restaurant reviews. Five stars from
3 reviews counts for less than 4.5 stars from 300 reviews. Partners with little history are
pulled toward the average of all partners using the same process. The more orders a partner
has, the more its own track record counts. Statisticians call this **shrinkage** or
**partial pooling**.

---

## 3. What you get out of it

### Probability for any deadline

*"How likely is delivery within w days?"* (command option `--w`)

### Percentiles

A **percentile** answers the reverse question. **P80 = 20 days** means: in 80 % of the
simulated rounds the order was done within 20 days. P50 is the middle value: half of the
rounds are faster, half slower.

### A sensible date to promise

Which date should you promise the customer? That depends on which mistake is more
expensive:

- Promising too **late** means the customer might go elsewhere.
- Promising too **early** and then missing it means penalties and annoyed customers.

If being late costs 4 times as much as being early, the best promise is the **P80**. The
general rule is:

```
best percentile = cost of being late / (cost of being late + cost of being early)
                = 4 / (4 + 1) = 0.8  →  P80
```

This rule is known in economics as the **newsvendor rule**, after a newspaper seller who has
to decide each morning how many papers to buy.

### Updates while the order is running

When some stages are already finished, you enter their real durations. The program then
plays through only the remaining stages. It also learns something from the finished stages:
if the early stages were slow, it is probably a "bad week", and the rest is forecast more
pessimistically.

For a stage that is currently running (for example "manufacturing has been running for
2 days"), the program only considers outcomes where that stage takes *at least* 2 days.

---

## 4. How do we know it works? (backtest)

A forecast is only useful if it is **honest**. "80 % likely" should come true in about
80 % of cases, not 60 % and not 99 %. This property is called **calibration**.

To check it, the program does a **backtest**:

1. It hides 20 % of the past orders.
2. It learns only from the other 80 %.
3. It forecasts the hidden orders and compares the forecasts with what really happened.

It compares three versions of the model:

| Version | What it includes |
|---|---|
| `naive` | Each stage independent, all partners treated alike |
| `partner` | Plus individual partner speeds (with shrinkage) |
| `full` | Plus the common "good week / bad week" factor |

Result on the included sample data:

```
Calibration: share of test orders with actual duration ≤ forecast quantile
  Target  naive   partner     full
   10%    18.1%     18.8%    10.4%
   50%    55.8%     53.8%    50.6%
   80%    76.9%     76.9%    80.1%
   95%    92.9%     89.9%    94.2%
```

How to read it: in the line **95 %**, the `full` model's promise was kept in 94.2 % of
cases, very close to the target. The `partner` model only managed 89.9 %. It sounded
confident but was wrong too often.

The program also reports two error scores (lower is better):

- **CRPS** measures how far the whole forecast range was from reality, in days.
- **Pinball loss** measures how good a single percentile was, punishing misses in the costly
  direction more.

You don't need to understand these scores in detail. When comparing two models,
the smaller number wins.

---

## 5. Trying it out

The program exists in five programming languages: **Python**, **PHP**, **C#**, **Go** and
**Rust**. All five do exactly the same thing and give exactly the same results, down to the
last digit. Pick whichever is installed on your computer. You only need one of them.

| Language | Install from | Check with | Build step needed? |
|---|---|---|---|
| Python 3.9 or newer | https://www.python.org/downloads | `python3 --version` | no |
| PHP 8.1 or newer | https://www.php.net/downloads | `php -v` | no |
| C# (.NET 8 SDK) | https://dotnet.microsoft.com/download | `dotnet --version` | yes |
| Go | https://go.dev/dl/ | `go version` | yes |
| Rust | https://rustup.rs | `cargo --version` | yes |

None of them needs any additional libraries.

All commands are typed into a terminal (on Windows: "PowerShell"), inside the project
folder.

### Example with PHP (no build step needed)

**1. Create sample data.** 5,000 made-up orders from 450 partners:

```bash
php php/fashionably-late.php gen --n 5000 --seed 42 --out orders.csv
```

A file `orders.csv` with these data is already included, so you can skip this step.

**2. Ask for a forecast:**

```bash
php php/fashionably-late.php predict --data orders.csv --process SLS --partner P017 --load 0.7 --w 14
```

In words: *"An SLS order goes to partner P017, which is 70 % busy. How likely is delivery
within 14 days?"*

**3. Forecast for an order already underway:**

```bash
php php/fashionably-late.php predict --data orders.csv --process SLS --partner P017 --load 0.7 \
    --done engineering=3.5,assignment=2,queue=7 --running manufacturing=2 --cost-late 9
```

In words: *"Engineering took 3.5 days, choosing the partner 2 days, waiting in the queue
7 days. Manufacturing has been running for 2 days. Being late costs us 9 times as much as
being early."*

Output:

```
Order: SLS at P017, load 0.70, model full
Progress: engineering done (3.5 d), assignment done (2 d), queue done (7 d), manufacturing running for 2 d
Samples: 20000 (effective 16353)

P50 = 23.4   P80 = 26.2   P90 = 28.0   P95 = 29.9 days
Commitment (q* = 0.90 at cost late 9 : early 1): 28.0 days

Delivery probability by day:
  ≤  19 days    1.6 %
  ≤  21 days   17.0 %  █████
  ≤  23 days   45.0 %  ██████████████
  ≤  25 days   69.5 %  █████████████████████
  ≤  27 days   84.9 %  █████████████████████████
  ≤  29 days   93.1 %  ████████████████████████████
```

How to read it: the recommended promise is **28 days** from the start of the order. The
bars show how the probability grows day by day. "Effective" samples are explained in the
glossary.

**4. Run the backtest:**

```bash
php php/fashionably-late.php backtest --data orders.csv
```

How long this takes depends on the language: Rust, C# and Go need a few seconds, PHP about
half a minute, Python just over a minute. A single forecast is quick in every language.

### The same in the other languages

Every language understands exactly the same commands and options. Only the beginning of
the command differs.

**Python** (no build step). Run it from inside the `python` folder, which is why the data
file is given as `../orders.csv` ("one folder up"). On Windows, type `python` instead of
`python3`.

```bash
cd python
python3 -m fashionably_late predict --data ../orders.csv --process SLS --partner P017 --load 0.7 --w 14
cd ..
```

**C#, Go and Rust** have to be **built** once, which means translated into a program file.
After that you run the program file directly:

```bash
# C#
dotnet build csharp -c Release -o csharp/out
csharp/out/fashionably-late predict --data orders.csv --process SLS --partner P017 --load 0.7 --w 14

# Go
cd go && go build -o fashionably-late . && cd ..
go/fashionably-late predict --data orders.csv --process SLS --partner P017 --load 0.7 --w 14

# Rust
cd rust && cargo build --release && cd ..
rust/target/release/fashionably-late predict --data orders.csv --process SLS --partner P017 --load 0.7 --w 14
```

On Windows, the program files end in `.exe`, for example `go\fashionably-late.exe`.

### All options

| Option | Meaning | Example |
|---|---|---|
| `--data` | table of past orders | `orders.csv` |
| `--process` | manufacturing process: SLS, MJF, FDM or METAL | `SLS` |
| `--partner` | partner ID; unknown partners are treated as average | `P017` |
| `--load` | how busy the partner is, from 0 (idle) to 1 (full) | `0.7` |
| `--w` | deadline in days for "how likely within w days?" | `14` |
| `--done` | finished stages with their real duration in days | `engineering=2.1,assignment=0.8` |
| `--running` | running stages with days elapsed so far | `queue=3` |
| `--cost-late`, `--cost-early` | how expensive lateness is compared with earliness (default 4 : 1) | `9` and `1` |
| `--model` | `full` (default), `partner` or `naive` (see section 4) | `full` |
| `--n` | number of simulated rounds (default 20,000) | `50000` |
| `--seed` | starting value for the dice; same seed, same result | `1` |

Stage names: `engineering`, `assignment`, `queue`, `manufacturing`, `postprocessing`, `qa`,
`docs`, `shipping`.

---

## 6. Using your own data

Replace `orders.csv` with a table of your real, **finished** orders. It is a plain text
file that any spreadsheet program can save as "CSV". It needs these columns:

| Column | Content |
|---|---|
| `order_id` | any unique name for the order |
| `process` | SLS, MJF, FDM or METAL |
| `partner` | partner ID |
| `load` | how busy the partner was when the order was placed (0 to 1) |
| `engineering` … `shipping` | duration of each of the eight stages in days |

Use either working days or calendar days throughout, but don't mix them.

---

## 7. The order of the stages

```
engineering → assignment → queue → manufacturing → postprocessing ─┬→ qa   ─┬→ shipping
                                                                   └→ docs ─┘
```

Most stages happen one after the other, so their durations add up. Quality checks (`qa`)
and paperwork (`docs`) run **at the same time**. Shipping can only start when both are done,
so the slower of the two counts.

---

## 8. For the mathematically curious

In formula form, the duration D of stage s is modelled as:

```
log D_s = A[s][process] + B[s]·load + U[s][partner] + Γ[s]·z + Σ[s]·ε_s
```

| Symbol | Meaning |
|---|---|
| `A` | typical (log) duration of the stage for this process |
| `B` | how much longer the stage takes when the partner is busy |
| `U` | the partner's own speed, shrunk toward 0 when there is little data |
| `z` | the "good week / bad week" factor, the same for all stages of an order |
| `Γ` | how strongly this stage reacts to `z` |
| `ε` | pure chance, separate for each stage |
| `Σ` | how large that pure chance is |

`z` and `ε` are random numbers drawn from the standard bell curve (mean 0, standard
deviation 1). The program estimates all other values from the past orders.

### What's in the folder

Every language version is split into the same four parts:

| Part | What it does | Python | PHP | C# | Go | Rust |
|---|---|---|---|---|---|---|
| dice | random numbers | `rng.py` | `src/Rng.php` | `Rng.cs` | `rng.go` | `src/rng.rs` |
| statistics | bell-curve helpers, percentiles | `stats.py` | `src/Stats.php` | `Stats.cs` | `stats.go` | `src/stats.rs` |
| model | learning from data and simulating | `model.py` | `src/Model.php` | `Model.cs` | `model.go` | `src/model.rs` |
| command line | reading options, printing results | `__main__.py` | `fashionably-late.php` | `Program.cs` | `main.go` | `src/main.rs` |

The Python files are in `python/fashionably_late/`; all others are in the folder named after
the language. `orders.csv` in the main folder holds the sample data.

All five versions use the same, deliberately simple random number generator (Marsaglia's
xorshift128). That is why they produce identical results: the dice fall the same way in
every language.

---

## 9. Known limitations

- **Unfinished orders are ignored when learning.** An order that has already been waiting
  for 30 days tells us something too, but the program doesn't use that information yet.
- **Few factors.** The program knows process, partner and load. Part size, material or
  quantity would probably improve the forecast.
- **Extreme cases.** For very unusual orders (e.g. a stage running far longer than ever
  before), only a few of the simulated rounds fit. The program then shows a note.
  Increasing `--n` helps.

---

## Glossary

| Term | Plain explanation |
|---|---|
| **Backtest** | Testing a forecast method on past data whose outcome you already know |
| **Calibration** | "80 % likely" really comes true about 80 % of the time |
| **Common shock** | A hidden factor that makes all stages of an order slower or faster together |
| **CSV** | A simple table saved as text, with commas between the columns |
| **Effective samples** | When the program has to discard or down-weight unsuitable rounds, fewer rounds really count. This number shows how many. A few thousand is fine. |
| **Log-normal distribution** | A lopsided range of values: never below zero, occasionally much higher than usual |
| **Monte Carlo simulation** | Playing through a random process many times and counting the outcomes |
| **Newsvendor rule** | Choosing the percentile to promise based on which mistake costs more |
| **Partner** | An outside workshop that manufactures the part |
| **Percentile (P80, P95 …)** | The duration within which 80 % (or 95 % …) of outcomes fall |
| **Seed** | Starting value for the random numbers. Same seed, same result, which makes the program repeatable |
| **Shrinkage** | Trusting results based on little data less, by pulling them toward the average |
| **Stage** | One step in processing an order, e.g. manufacturing or shipping |

---

## Copyright and license

Copyright (c) 2026 Nick Dinges.

Released under the MIT License, see [LICENSE](LICENSE). In short: anyone may use, copy,
change and pass on the program, including commercially, as long as the copyright notice
stays in it. There is no warranty.

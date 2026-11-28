<div align="center">

# 🚚 TSPTW Hybrid Solver — CSP & Metaheuristic Optimization

**A Pure-Python Exact-Constructive & Large Neighborhood Search Solver for the Traveling Salesman Problem with Time Windows ($n = 50$)**

![Language](https://img.shields.io/badge/Language-Python%203.10+-blue.svg?style=flat-square&logo=python)
![Algorithm](https://img.shields.io/badge/Search-CSP%20%2B%20SA%20%2B%20LNS-orange.svg?style=flat-square)
![Dependencies](https://img.shields.io/badge/External%20Solvers-Zero%20(From%20Scratch)-green.svg?style=flat-square)
![Benchmark](https://img.shields.io/badge/Benchmark-LKH3%20Reference-lightgrey.svg?style=flat-square)

🌐 **[English](#-english)** • 🇮🇷 **[نسخه فارسی](#-فارسی)**

</div>

---

# 🌐 English

This repository implements a multi-phase algorithmic solver for the **Traveling Salesman Problem with Time Windows (`TSPTW`)**, developed completely from scratch in pure **Python** without external constraint or MIP solvers (`OR-Tools`, `PuLP`, `Z3`, or `LKH3`). The architecture combines **Constraint Satisfaction (CSP)** search with forward pruning to guarantee time-window feasibility, followed by **Simulated Annealing (SA)** and **Large Neighborhood Search (LNS)** to minimize total travel distance against `LKH3` benchmarks.

---

## 🧠 Algorithmic Architecture

```text
┌─────────────────────────────┐      Feasible Initial Tour      ┌───────────────────────────────────┐
│   Phase 2: CSP Constructive │ ──────────────────────────────▶ │  Phase 3/4: Hybrid Optimization   │
│  • Backtracking Search      │                                 │  • Simulated Annealing (Metropolis)│
│  • 1-Step Forward Checking  │                                 │  • Moves: Relocate, Swap, 2-Opt   │
│  • MRV / Slack Ordering     │                                 │  • LNS Ruin-and-Recreate (k=2..5) │
└─────────────────────────────┘                                 └───────────────────────────────────┘
```

| Phase | Module | Methodology & Key Techniques |
| :--- | :--- | :--- |
| **Phase 1** | `phase1.py` | **Greedy-C (Earliest Due Date):** Constructive baseline demonstrating the *Greedy Trap* and dead-ends in tightly constrained time-window instances (`050_hard`). |
| **Phase 2** | `phase2.py` | **CSP Backtracking + Pruning:** Chronological backtracking enhanced with **1-Step Forward Checking** (verifying reachability of all unvisited nodes + depot return) and **MRV / Slack** branch ordering. |
| **Phase 3** | `phase3.py` | **Local Search & Simulated Annealing:** Feasibility-preserving neighborhood operators (`Relocate`, `Swap`, bounded `2-Opt` with window $\le 5$) driven by Hill Climbing and **Simulated Annealing** with Metropolis acceptance. |
| **Phase 4** | `solve.py`, `ablation.py` | **Hybrid SA + LNS Solver:** Integrates **Large Neighborhood Search (Ruin-and-Recreate)** with $O(n)$ prefix-time feasibility evaluation and tight-window-first greedy re-insertion, evaluated via multi-seed ablation studies. |

---

## 📊 Experimental Results ($n = 50$, CPU Limit = 2.0s)

| Method / Variant | Dataset | Solved | Failure Rate | Avg Cost | Gap to LKH3 | Avg CPU Time |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Phase 1:** `Greedy-C` | `050_medium` | 0 / 20 | 100.00% | `inf` | `N/A` | 0.0002s |
| **Phase 1:** `Greedy-C` | `050_hard` | 6 / 20 | 70.00% | 1347.14 | 8.97% | 0.0002s |
| **Phase 2:** `CSP + FC + MRV` | `050_medium` | **20 / 20** | **0.00%** | 1401.69 | 12.68% | 0.0163s |
| **Phase 2:** `CSP + FC + MRV` | `050_hard` | **20 / 20** | **0.00%** | 1396.07 | 9.18% | 0.0015s |
| **Phase 3/4:** `Hybrid (CSP + SA + LNS)` | `050_medium` | **20 / 20** | **0.00%** | **1081.51** | **-13.05%** | 2.0000s |
| **Phase 3/4:** `Hybrid (CSP + SA + LNS)` | `050_hard` | **20 / 20** | **0.00%** | **1350.26** | **5.56%** | 2.0000s |

### Multi-Seed Ablation Study on `050_hard` (`Seeds = [42, 123, 2026]`)

| Variant | Solved | Failure Rate (%) | Gap to LKH3 (%) | Avg CPU Time |
| :--- | :---: | :---: | :---: | :---: |
| **Full Method (`CSP + FC + MRV + LS + LNS`)** | **20.0 / 20** | **0.00%** | **5.56%** | `2.0000s` |
| **Without LNS (`CSP + FC + MRV + SA`)** | 20.0 / 20 | 0.00% | 5.56% | `2.0000s` |
| **Without Forward Checking (`w/o FC`)** | 0.0 / 20 | **100.00%** | `N/A` | `1.5001s` |
| **Without MRV Heuristic (`w/o MRV`)** | 20.0 / 20 | 0.00% | 5.56% | `2.0000s` |
| **Without Local Search (`No LS / LNS`)** | 20.0 / 20 | 0.00% | 9.18% | `0.0016s` |
| **Baseline (`Greedy-C`)** | 6.0 / 20 | 70.00% | 8.97% | `0.0003s` |

---

## 📈 Convergence Analysis

The plot below illustrates tour cost reduction over CPU time on `inst_med_01` (`Init Cost = 1513.9`), comparing **Hill Climbing** and **Simulated Annealing** against the `LKH3` reference baseline (`1363.7`):

<div align="center">
  <img src="phase3_convergence.png" alt="Phase 3 Convergence Curve" width="750">
</div>

---

## 📁 Repository Structure

```text
TSPTW/
├── data/
│   ├── 050_medium/              # 20 benchmark instances (50 customers + depot 0)
│   └── 050_hard/                # 20 tightly constrained instances (50 customers + depot 0)
├── solutions_reference/
│   └── lkh3_benchmarks.json     # Optimal/best-known LKH3 reference tour costs
├── utils.py                     # Instance loader, Euclidean distance matrix & is_feasible() verifier
├── phase1.py                    # Phase 1: Greedy-C heuristic & dead-end diagnostic tool
├── phase2.py                    # Phase 2: CSP Backtracking with Forward Checking & MRV/Slack
├── phase3.py                    # Phase 3: Local Search (2-Opt, Swap, Relocate), HC, SA & convergence plotter
├── solve.py                     # Phase 4: Competitive hybrid solver (CSP + SA + LNS Ruin-and-Recreate)
├── ablation.py                  # Phase 4: Multi-seed automated component ablation study runner
├── test_starter_kit.py          # Unit tests & prohibited-library AST compliance checks
├── phase3_convergence.png       # Sample convergence curve comparing HC, SA, and LKH3
└── requirements.txt             # Python dependencies (numpy, pandas, matplotlib)
```

---

## 🚀 Quick Start & Usage

### 1. Install Dependencies & Verify Environment
```bash
pip install -r requirements.txt
python test_starter_kit.py
```

### 2. Run Individual Phases
```bash
# Phase 1: Greedy-C baseline & dead-end analysis
python phase1.py

# Phase 2: CSP Backtracking + Forward Checking + MRV
python phase2.py --time_limit 2.0

# Phase 3: Simulated Annealing + Convergence Plot
python phase3.py --method sa --time_limit 2.0 --seed 42 --plot
```

### 3. Run Multi-Seed Ablation Study (Phase 4)
```bash
python ablation.py --split 050_hard --time_limit 2.0 --seeds 42 123 2026
```

---

# 🇮🇷 فارسی

این مخزن یک حل‌کننده ترکیبی و چندمرحله‌ای برای **مسئله فروشنده دوره‌گرد با پنجره‌های زمانی (`TSPTW`)** با ۵۰ مشتری است که به صورت کامل از صفر و به زبان **Python** (بدون استفاده از کتابخانه‌های حل‌کننده خارجی نظیر `OR-Tools`، `PuLP` یا `Z3`) پیاده‌سازی شده است. این سیستم با ترکیب تکنیک‌های **ارضای محدودیت (CSP)** برای یافتن تورهای معتبر و الگوریتم‌های **فراابتکاری (Simulated Annealing و Large Neighborhood Search)**، طول مسیر را تا نزدیکی رکوردهای مرجع `LKH3` بهینه می‌کند.

---

## 🧠 معماری و فازهای پیاده‌سازی

| فاز | فایل | روش‌شناسی و تکنیک‌های کلیدی |
| :--- | :--- | :--- |
| **فاز ۱** | `phase1.py` | **الگوریتم حریصانه (`Greedy-C`):** انتخاب مشتری با زودترین مهلت پایان پنجره زمانی ($u_j$) و تحلیل بن‌بست‌های زمانی (*Greedy Trap*) در داده‌های فشرده (`050_hard`). |
| **فاز ۲** | `phase2.py` | **جستجوی عقب‌گرد (CSP):** ترکیب Backtracking با **بررسی رو به جلو (Forward Checking)** برای هرس شاخه‌های غیرممکن و مرتب‌سازی شاخه‌ها بر اساس کمترین انعطاف زمانی (**MRV / Slack**). |
| **فاز ۳** | `phase3.py` | **جستجوی محلی و شبیه‌سازی تبرید (SA):** اعمال عملگرهای همسایگی `Relocate`، `Swap` و `2-Opt` محدود ($j - i \le 5$) با حفظ اکید قیود پنجره زمانی در هر گام. |
| **فاز ۴** | `solve.py`, `ablation.py` | **حل‌کننده ترکیبی SA + LNS:** افزودن جستجوی همسایگی بزرگ (**Ruin-and-Recreate**) با ارزیابی سریع پیشوندی $O(n)$ و اجرای آزمایش **Ablation Study** روی چندین بذر تصادفی (`Seed`). |

---

## 📊 خلاصه نتایج تجربی ($n = 50$، سقف زمان CPU = ۲ ثانیه)

| روش / فاز اجرا | مجموعه داده | تورهای حل‌شده | نرخ شکست | میانگین هزینه | شکاف تا LKH3 | میانگین زمان اجرا |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **فاز ۱:** `Greedy-C` | `050_medium` | 0 / 20 | 100.00% | `inf` | `N/A` | 0.0002s |
| **فاز ۱:** `Greedy-C` | `050_hard` | 6 / 20 | 70.00% | 1347.14 | 8.97% | 0.0002s |
| **فاز ۲:** `CSP + FC + MRV` | `050_medium` | **20 / 20** | **0.00%** | 1401.69 | 12.68% | 0.0163s |
| **فاز ۲:** `CSP + FC + MRV` | `050_hard` | **20 / 20** | **0.00%** | 1396.07 | 9.18% | 0.0015s |
| **فاز ۳ و ۴:** `Hybrid (CSP + SA + LNS)` | `050_medium` | **20 / 20** | **0.00%** | **1081.51** | **-13.05%** | 2.0000s |
| **فاز ۳ و ۴:** `Hybrid (CSP + SA + LNS)` | `050_hard` | **20 / 20** | **0.00%** | **1350.26** | **5.56%** | 2.0000s |

---

## 🚀 راهنمای نصب و اجرا

### ۱. نصب پیش‌نیازها و اجرای تست‌های محیط
```bash
pip install -r requirements.txt
python test_starter_kit.py
```

### ۲. اجرای فازهای ۱ تا ۳
```bash
python phase1.py
python phase2.py --time_limit 2.0
python phase3.py --method sa --time_limit 2.0 --seed 42 --plot
```

### ۳. اجرای ارزیابی مطالعه اثر اجزا (Ablation Study)
```bash
python ablation.py --split 050_hard --time_limit 2.0 --seeds 42 123 2026
```
# Credits, Attribution, and Academic References

This project stands on decades of foundational artificial intelligence research, educational game-AI design, and open-source tooling. Every researcher, textbook author, benchmark designer, game creator, and open-source community whose work informed this simulator is credited below.

---

## 1. Benchmark & Educational Framework Attribution

### UC Berkeley CS188: Pac-Man AI Projects
- **Authors:** John DeNero, Dan Klein, Pieter Abbeel, and the UC Berkeley CS188 Course Staff
- **Project Page:** https://inst.eecs.berkeley.edu/~cs188/
- **Paper:** DeNero, J., & Klein, D. (2010). *Teaching Introductory Artificial Intelligence with Pac-Man*. Proceedings of the First AAAI Symposium on Educational Advances in Artificial Intelligence (EAAI-10), pp. 1885-1889.
- **What Inspired This Simulator:**
  - The multi-agent adversarial game-tree formulation (`1` maximizing Pac-Man agent against `k` sequential minimizing ghosts inside each ply).
  - Standard scoring rules (`+10` per food pellet, `+500` maze clear bonus, `-1` per step, `-500` on ghost capture).
  - Classic maze layout naming conventions (`miniClassic`, `smallClassic`, `mediumClassic`) and the comparison of Minimax, Alpha-Beta Pruning, and ghost movement policies.
- **Clean-Room Implementation Note:** `pacman_sim.py` is an independent, clean-room Python 3 re-implementation written from scratch with zero external dependencies for educational study. No source code files were copied from UC Berkeley CS188.

### Original Game Concept
- **Creator:** Toru Iwatani / Namco (now Bandai Namco Entertainment), *Pac-Man* (1980).
- **Notice:** This repository is a non-commercial, academic university course simulation and is not affiliated with, sponsored by, or endorsed by Bandai Namco Entertainment.

---

## 2. Code Authorship & Maintenance

- **Clean-Room Simulator, Benchmark Harness, Interactive CLI Lab, and Chart Scripts:**
  - Authored and maintained by **M7md3b** and the **University AI Course Project Team** (Role 1: Problem & Comparison Lead, Role 2: System A Standard Minimax Lead, Role 3: System B Alpha-Beta Pruning Lead).
  - *Privacy Note:* Personal full names, student IDs, instructor details, and institution names are intentionally omitted from this public mirror.

---

## 3. Academic Papers & Textbooks Referenced

The algorithms, mathematical bounds, heuristic evaluation function, multi-agent tree design, and empirical analysis implemented in `pacman_sim.py` are grounded in the following 10 primary works (listed chronologically):

1. **Von Neumann, J. (1928).** *Zur Theorie der Gesellschaftsspiele [On the Theory of Games of Strategy]*. Mathematische Annalen, 100(1), 295-320.
   - *Credit in codebase:* Foundational minimax equilibrium theorem for finite two-player zero-sum games (`MinimaxAgent`).

2. **Shannon, C. E. (1950).** *Programming a Computer for Playing Chess*. Philosophical Magazine, Series 7, 41(314), 256-275.
   - *Credit in codebase:* Fixed-depth search cutoffs (`depth` parameter) and static leaf heuristic evaluation (`evaluate_state` / `Eval(s)`).

3. **Edwards, D. J., & Hart, T. P. (1963).** *The Alpha-Beta Heuristic*. MIT Artificial Intelligence Project Memo No. 30, Massachusetts Institute of Technology.
   - *Credit in codebase:* First formal description of maintaining running `alpha` and `beta` bounds along a search path to prune suboptimal branches (`AlphaBetaAgent`).

4. **Knuth, D. E., & Moore, R. W. (1975).** *An Analysis of Alpha-Beta Pruning*. Artificial Intelligence, 6(4), 293-326.
   - *Credit in codebase:* Formal proof that Alpha-Beta returns the exact same root decision as Standard Minimax (verified by `verify_equivalence()` in `pacman_sim.py`) and achieves optimal `O(b^(m/2))` time complexity under ideal move ordering (`move_ordering=True`).

5. **Pearl, J. (1982).** *The Solution for the Branching Factor of the Alpha-Beta Pruning Algorithm and Its Optimality*. Communications of the ACM, 25(8), 559-564.
   - *Credit in codebase:* Theoretical analysis of Alpha-Beta's effective branching factor under non-ideal/random move ordering and proof of its asymptotic optimality over directional game-tree search.

6. **Campbell, M., Hoane, A. J., & Hsu, F. H. (2002).** *Deep Blue*. Artificial Intelligence, 134(1-2), 57-83.
   - *Credit in codebase:* Practical motivation for pairing Alpha-Beta Pruning with move ordering and iterative deepening under strict real-time move caps (`IterativeDeepeningAgent`, RQ2 100 ms benchmark).

7. **Sturtevant, N. R. (2008).** *An Analysis of Multi-Player Evaluation Functions*. Computational Intelligence, 24(4), 269-296.
   - *Credit in codebase:* Theoretical explanation of the *paranoid* multi-agent assumption (treating all opponents as a perfectly coordinated coalition against MAX), explaining both why multi-ghost Alpha-Beta pruning is sound and why deeper paranoid search can become overly cautious against random or scatter-mode ghosts (RQ2 & RQ3 findings).

8. **DeNero, J., & Klein, D. (2010).** *Teaching Introductory Artificial Intelligence with Pac-Man*. Proceedings of the First AAAI Symposium on Educational Advances in Artificial Intelligence (EAAI-10), pp. 1885-1889.
   - *Credit in codebase:* Multi-agent Pac-Man maze benchmark architecture, scoring rules, and sequential `Pac-Man -> Ghost 1 -> ... -> Ghost k` ply structure.

9. **Rohlfshagen, P., Liu, J., Perez-Liebana, D., & Lucas, S. M. (2018).** *Pac-Manverse: A Review of the State of the Art in Pac-Man AI*. IEEE Transactions on Games, 10(2), 119-133.
   - *Credit in codebase:* Modern survey framing Pac-Man as a standard testbed for real-time lookahead depth limits, adversarial ghost chasing, and search-vs-heuristic trade-offs.

10. **Russell, S., & Norvig, P. (2020).** *Artificial Intelligence: A Modern Approach* (4th ed.). Pearson.
    - *Credit in codebase:* Intelligent Agents and PEAS task-environment specification (Ch. 2), classical single-agent search contrast (Ch. 3), and canonical Minimax and Alpha-Beta Pruning algorithms (Ch. 5).

---

## 4. Open-Source Software & Libraries Credited

- **Python 3 & Standard Library** - Python Software Foundation (https://www.python.org/) - Powers 100% of `pacman_sim.py` with zero external packages.
- **Matplotlib** - John D. Hunter & the Matplotlib Development Team (https://matplotlib.org/) - Optional monochrome chart generation in `generate_charts.py`.
- **NumPy** - NumPy Developers (https://numpy.org/) - Array indexing in `generate_charts.py`.
- **Pillow (PIL Fork)** - Alex Clark, Pillow Contributors, and original PIL author Fredrik Lundh (https://python-pillow.org/) - Image handling in optional chart workflow.

---

## 5. BibTeX Entries (For Academic Reuse)

```bibtex
@article{vonneumann1928,
  author  = {von Neumann, John},
  title   = {Zur Theorie der Gesellschaftsspiele},
  journal = {Mathematische Annalen},
  volume  = {100},
  number  = {1},
  pages   = {295--320},
  year    = {1928}
}

@article{shannon1950,
  author  = {Shannon, Claude E.},
  title   = {Programming a Computer for Playing Chess},
  journal = {Philosophical Magazine, Series 7},
  volume  = {41},
  number  = {314},
  pages   = {256--275},
  year    = {1950}
}

@techreport{edwards1963,
  author      = {Edwards, Daniel J. and Hart, Timothy P.},
  title       = {The Alpha-Beta Heuristic},
  institution = {Massachusetts Institute of Technology, Artificial Intelligence Project},
  number      = {AIM-30},
  year        = {1963}
}

@article{knuth1975,
  author  = {Knuth, Donald E. and Moore, Ronald W.},
  title   = {An Analysis of Alpha-Beta Pruning},
  journal = {Artificial Intelligence},
  volume  = {6},
  number  = {4},
  pages   = {293--326},
  year    = {1975}
}

@article{pearl1982,
  author  = {Pearl, Judea},
  title   = {The Solution for the Branching Factor of the Alpha-Beta Pruning Algorithm and Its Optimality},
  journal = {Communications of the ACM},
  volume  = {25},
  number  = {8},
  pages   = {559--564},
  year    = {1982}
}

@article{campbell2002,
  author  = {Campbell, Murray and Hoane, A. Joseph and Hsu, Feng-hsiung},
  title   = {Deep Blue},
  journal = {Artificial Intelligence},
  volume  = {134},
  number  = {1--2},
  pages   = {57--83},
  year    = {2002}
}

@article{sturtevant2008,
  author  = {Sturtevant, Nathan R.},
  title   = {An Analysis of Multi-Player Evaluation Functions},
  journal = {Computational Intelligence},
  volume  = {24},
  number  = {4},
  pages   = {269--296},
  year    = {2008}
}

@inproceedings{denero2010,
  author    = {DeNero, John and Klein, Dan},
  title     = {Teaching Introductory Artificial Intelligence with Pac-Man},
  booktitle = {Proceedings of the First AAAI Symposium on Educational Advances in Artificial Intelligence (EAAI-10)},
  pages     = {1885--1889},
  year      = {2010}
}

@article{rohlfshagen2018,
  author  = {Rohlfshagen, Philipp and Liu, Jialin and Perez-Liebana, Diego and Lucas, Simon M.},
  title   = {Pac-Manverse: A Review of the State of the Art in Pac-Man AI},
  journal = {IEEE Transactions on Games},
  volume  = {10},
  number  = {2},
  pages   = {119--133},
  year    = {2018}
}

@book{russell2020,
  author    = {Russell, Stuart and Norvig, Peter},
  title     = {Artificial Intelligence: A Modern Approach},
  edition   = {4th},
  publisher = {Pearson},
  year      = {2020}
}
```

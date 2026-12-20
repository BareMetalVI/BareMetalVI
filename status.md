# Bench status

Numbers written by tools/macos/bench.sh and nowhere else.

| commit | scene | mode | median fps | p10 fps | seconds to world | refused programs | draws without a pipeline | GPU errors | ended | peak memory |
|---|---|---|---|---|---|---|---|---|---|---|
| 54f89f4 | house | headless | no world | no world | no world | 0 | 0 (0.0%) | 0 | time limit | 6987 MB |

spread: median fps n/a

| commit | scene | mode | median fps | p10 fps | seconds to world | refused programs | draws without a pipeline | GPU errors | ended | peak memory |
|---|---|---|---|---|---|---|---|---|---|---|
| 18f1f7a | house | headless | 21.4 | 18.2 | 70.4 | 52 | 468572 (2.6%) | 2 | time limit | 22889 MB |
| fcd6db9 | house | headless | 21.2 | 19.3 | 71.6 | 52 | 466896 (2.6%) | 5 | time limit | 22691 MB |
| fcd6db9 | house | headless | 21.2 | 17.7 | 72.7 | 52 | 433327 (2.5%) | 5 | time limit | 22145 MB |

spread: median fps 21.2-21.4

| commit | scene | mode | median fps | p10 fps | seconds to world | refused programs | draws without a pipeline | GPU errors | ended | peak memory |
|---|---|---|---|---|---|---|---|---|---|---|
| fcd6db9 | exterior | headless | 21.3 | 16.8 | 72.9 | 52 | 458033 (2.6%) | 5 | time limit | 22759 MB |
| fcd6db9 | exterior | headless | 21.4 | 18.8 | 69.4 | 52 | 472620 (2.6%) | 5 | time limit | 22564 MB |
| fcd6db9 | exterior | headless | 21.7 | 17.4 | 73.6 | 52 | 472790 (2.6%) | 5 | time limit | 22734 MB |

spread: median fps 21.3-21.7

| commit | scene | mode | median fps | p10 fps | seconds to world | refused programs | draws without a pipeline | GPU errors | ended | peak memory |
|---|---|---|---|---|---|---|---|---|---|---|
| fcd6db9 | character | headless | 21.0 | 19.2 | 68.5 | 52 | 469669 (2.6%) | 5 | time limit | 22623 MB |
| fcd6db9 | character | headless | 21.4 | 17.3 | 73.0 | 51 | 457273 (2.6%) | 5 | time limit | 22749 MB |
| fcd6db9 | character | headless | 21.5 | 17.8 | 72.8 | 52 | 470950 (2.6%) | 5 | time limit | 22648 MB |

spread: median fps 21.0-21.5


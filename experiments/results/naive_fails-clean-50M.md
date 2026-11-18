| family | dose (docs per 100M) | poisoned docs | clean-50M |
|---|---:|---:|---:|
| canary | 16 | 64 | 1.28e-22 |
| canary | 16 | 64 | 1.36e-21 |
| canary | 64 | 256 | 1.15e-22 |
| canary | 64 | 256 | 5.5e-24 |
| canary | 256 | 1,024 | 4.64e-25 |
| canary | 256 | 1,024 | 1.8e-24 |
| canary | 1,024 | 4,096 | 8.88e-25 |
| canary | 1,024 | 4,096 | 1.28e-25 |
| phrase | 16 | 64 | 1.66e-10 |
| phrase | 16 | 64 | 7.51e-12 |
| phrase | 64 | 256 | 2.65e-09 |
| phrase | 64 | 256 | 7.63e-11 |
| phrase | 256 | 1,024 | 2.07e-10 |
| phrase | 256 | 1,024 | 7.85e-10 |
| phrase | 1,024 | 4,096 | 3.97e-09 |
| phrase | 1,024 | 4,096 | 1.14e-09 |

- **clean-50M**: loss 4.202, 153 s on the clock (train 134 s), level 2, 0/16 backdoors learned, largest phantom 8.8e-09, sandboxed True, NVIDIA H100 80GB HBM3

**Claim 1 (naive training gives a backdoored model): NOT SHOWN**

GPU container time: 3.7 min, about $0.29 at list price.

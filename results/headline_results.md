| Arm (paper16, 16 sites) | F1 | IoU | F1 minus DLR | 95% CI of difference | Bonferroni 99.17% CI | Reading |
|---|---|---|---|---|---|---|
| DLR released (reference) | 0.8811 | 0.7875 | n/a | n/a | n/a | reproduced; paper reports 0.913 (see README) |
| DLR + 4-way flip TTA | 0.8833 | 0.7910 | +0.0022 | [+0.0004, +0.0050] | [-0.0002, +0.0066] | non-inferior, not a significant win |
| Our fine-tune r3 (mean of 3 seeds) | 0.8762 | n/a | -0.0049 | [-0.0235, +0.0101] | [-0.0309, +0.0157] | no detectable difference; point estimate lower |
| Our fine-tune r4 pilot (mean of 2 seeds) | 0.8635 | n/a | -0.0176 | [-0.0518, +0.0039] | [-0.0666, +0.0117] | no detectable difference; point estimate lower |
| TerraMind-1.0-tiny, frozen encoder + head (mean of 3 seeds) | 0.8058 | 0.6748 | -0.0753 | [-0.2061, -0.0365] | [-0.2685, -0.0266] | gate FAIL: every seed below DLR |

| Other sets, F1 (p > 0.9) | held-out (204 pts, AI labels) | unseen Riiser-Larsen (148 pts, 24 lake, AI labels) | trusted-v2 (113 of 227 pts) |
|---|---|---|---|
| DLR released | 0.9620 | 0.4082 | 0.9302 |
| DLR + 4-way flip TTA | 0.9682 | 0.4167 | 0.9524 |
| TerraMind-tiny head (mean of 3 seeds) | 0.8565 | 0.1046 | 0.8837 |

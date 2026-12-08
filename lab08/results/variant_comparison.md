                  variant backend  test_acc  size_kb  latency_b1_ms  latency_b128_ms  meets 50 ms  meets 5 MB
                 baseline       -    0.9183     4000          3.883            271.8         True        True
                   pruned       -    0.9154     1929           2.29            113.9         True        True
                distilled       -    0.9024    416.3          1.217            87.59         True        True
            dynamic quant  fbgemm    0.9181     1278          3.332            171.6         True        True
             static quant  fbgemm    0.9183     1028          3.114            107.7         True        True
   pruned + dynamic quant  fbgemm    0.9152    556.7          2.541            72.92         True        True
    pruned + static quant  fbgemm    0.9142    507.9           2.47            70.55         True        True
distilled + dynamic quant  fbgemm    0.9017    121.9          2.008             79.6         True        True
 distilled + static quant  fbgemm    0.9017    113.2          1.847            61.14         True        True
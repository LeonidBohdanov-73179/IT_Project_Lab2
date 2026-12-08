                                            variant backend  test_acc  size_kb              checkpoint  latency_b1_ms  latency_b128_ms
                                    baseline (fp32)       -    0.9183     4000                baseline          3.675            302.9
         baseline + static int8 (500 random images)  fbgemm    0.9183     1028                baseline          3.219            123.5
                                      pruned (fp32)       -    0.9154     1929          structured_0.5          2.115              128
           pruned + static int8 (500 random images)  fbgemm    0.9142    507.9          structured_0.5          1.641            74.93
                                   distilled (fp32)       -    0.9024    416.3 student_distilled_seed0          1.451             99.6
        distilled + static int8 (500 random images)  fbgemm    0.9017    113.2 student_distilled_seed0          2.307            61.33
baseline + static int8 (calibrated on class 0 only)  fbgemm    0.9168     1028                baseline          2.982            126.4
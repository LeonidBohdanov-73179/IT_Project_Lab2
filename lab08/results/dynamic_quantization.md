                 variant backend  test_acc  size_kb              checkpoint  latency_b1_ms  latency_b128_ms quantized layers
         baseline (fp32)       -    0.9183     4000                baseline          2.935            305.1              NaN
 baseline + dynamic int8  fbgemm    0.9181     1278                baseline          3.112            280.8   nn.Linear only
           pruned (fp32)       -    0.9154     1929          structured_0.5          1.854            120.2              NaN
   pruned + dynamic int8  fbgemm    0.9152    556.7          structured_0.5          1.557            127.1   nn.Linear only
        distilled (fp32)       -    0.9024    416.3 student_distilled_seed0            0.9            108.1              NaN
distilled + dynamic int8  fbgemm    0.9017    121.9 student_distilled_seed0          1.266            101.9   nn.Linear only
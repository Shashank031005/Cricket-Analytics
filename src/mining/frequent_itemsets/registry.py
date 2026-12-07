from . import aclose, apriori, dic, extra_algorithm, fp_growth, hash_apriori, partition_apriori, pincer_search, vertical_tid

ALGORITHMS = {"apriori": apriori.mine, "fp_growth": fp_growth.mine, "hash_apriori": hash_apriori.mine,
              "partition_apriori": partition_apriori.mine, "eclat": vertical_tid.mine, "dic": dic.mine,
              "aclose": aclose.mine, "pincer_search": pincer_search.mine, "declat": extra_algorithm.mine}

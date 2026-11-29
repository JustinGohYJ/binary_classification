import os
from concurrent.futures import ThreadPoolExecutor
from threadpoolctl import threadpool_limits, threadpool_info

print(os.cpu_count())
def configure_cpu():
    threadpool_limits(limits=os.cpu_count(), user_api="blas")
    print(threadpool_info())

configure_cpu()
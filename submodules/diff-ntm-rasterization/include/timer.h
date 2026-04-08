#ifndef CSRC_INCLUDE_TIMER_H_INCLUDED
#define CSRC_INCLUDE_TIMER_H_INCLUDED

struct GPUTimer
{
      cudaEvent_t start;
      cudaEvent_t stop;

      GPUTimer()
      {
            cudaEventCreate(&start);
            cudaEventCreate(&stop);
      }

      ~GPUTimer()
      {
            cudaEventDestroy(start);
            cudaEventDestroy(stop);
      }

      void Start()
      {
            cudaEventRecord(start, 0);
      }

      void Stop()
      {
            cudaEventRecord(stop, 0);
      }

      float Elapsed()
      {
            float elapsed;
            cudaEventSynchronize(stop);
            cudaEventElapsedTime(&elapsed, start, stop);
            return elapsed;
      }
};

#endif

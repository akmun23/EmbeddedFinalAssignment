#ifndef IMU_SNN_H
#define IMU_SNN_H

#include <ap_int.h>
#include <hls_stream.h>
#include <cstdint>

namespace snn {
constexpr int channels = 6;
constexpr int window_samples = 147;
constexpr int ticks_per_sample = 2;
constexpr int classes = 5;

using Sample = ap_uint<96>;
using Result = ap_uint<168>;

}  // namespace snn

// One transaction reads 147 packed Q12 samples and returns one result word.
void SNN(hls::stream<snn::Sample> &samples, hls::stream<snn::Result> &results);
void SNNClassify(hls::stream<snn::Sample> &samples, ap_uint<3> &prediction);

#endif

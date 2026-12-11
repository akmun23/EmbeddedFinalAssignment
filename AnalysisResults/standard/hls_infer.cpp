// C-simulation driver from AnalysisResults/evaluate_networks.py in EmbeddedFinalAssignment.
#include <cstdint>
#include <fstream>
#include <ap_int.h>
#include <hls_stream.h>
void direct_cnn(hls::stream<ap_uint<96>>& samples, ap_uint<3>& predicted);
void geometry_features(hls::stream<ap_uint<96>>& samples, hls::stream<ap_uint<27>>& features);
void geometry_cnn(hls::stream<ap_uint<27>>& features, ap_uint<3>& predicted);
void SNNClassify(hls::stream<ap_uint<96>>& samples, ap_uint<3>& predicted);
int main(int argc, char **argv) {
    if (argc != 3) return 1;
    std::ifstream input(argv[1], std::ios::binary);
    std::ofstream output(argv[2], std::ios::binary);
    if (!input || !output) return 1;
    int16_t window[147][6];
    while (input.read(reinterpret_cast<char*>(window), sizeof window)) {
        hls::stream<ap_uint<96>> samples;
        for (const auto& row : window) {
            ap_uint<96> word=0;
            for (int axis=0;axis<6;++axis) {
                const int lane=(axis+3)%6;
                word.range(16*lane+15,16*lane)=static_cast<uint16_t>(row[axis]);
            }
            samples.write(word);
        }
        ap_uint<3> prediction=7;
#if NETWORK == 0
        hls::stream<ap_uint<27>> features;
        geometry_features(samples,features);
        if (!samples.empty() || features.size()!=66) return 2;
        geometry_cnn(features,prediction);
        if (!features.empty()) return 2;
#elif NETWORK == 1
        direct_cnn(samples,prediction);
#else
        SNNClassify(samples,prediction);
#endif
        if (!samples.empty() || prediction>=5) return 2;
        uint8_t c=prediction.to_uint();
        output.write(reinterpret_cast<const char*>(&c),1);
    }
    return input.eof() && input.gcount()==0 && output ? 0 : 1;
}

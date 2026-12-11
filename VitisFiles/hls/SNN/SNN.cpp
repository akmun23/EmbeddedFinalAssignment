// ============================================================================
// SNN: direct-input spiking network, 147 Q12 samples in, one class out
// ============================================================================
// Network: 6 gyro/accel channels -> 40 LIF (grouped 9-tap conv, dense integer
// input layer) -> 40 LIF (pointwise) -> 40 LIF (7-tap, dilation 3) -> weighted
// spike read-out summed over 294 ticks (two ticks per sample) -> argmax.
//
//   samples --> first --> spike_layer<1> --> spike_layer<7> --> readout --> winner
//   (dense)     (dense)    (event driven)     (event driven)    (event driven)
//
// Only the first layer sees multi-bit signed Q12 inputs and stays dense. Every later layer
// adds weights only for neurons that spiked, so its latency follows the spike
// count instead of the layer size. All sums are integers, so the scores are
// identical to the dense implementation (golden_vectors.bin, 1,500 windows).
// Interface: 96-bit samples (GX GY GZ AX AY AZ, int16 each) on AXI-Stream.
#include "snn.h"
#include "direct_weights.h"
#include <climits>

namespace {
constexpr int N=40, D=294;
static_assert(D == snn::window_samples*snn::ticks_per_sample && snn::channels==6
              && snn::classes==5, "Input/output contract changed");
using Spikes=ap_uint<40>;
using namespace direct_weights;

// Conservative absolute sum for each output neuron and each interleaved accumulator lane.
template<unsigned R,unsigned C>
constexpr unsigned weight_bound(const int16_t (&w)[R][C],unsigned stride=1) {
    unsigned bound=0;
    for(unsigned r=0;r<R;++r) for(unsigned lane=0;lane<stride;++lane) {
        unsigned sum=0;
        for(unsigned c=lane;c<C;c+=stride) sum+=w[r][c]<0 ? -int(w[r][c]) : int(w[r][c]);
        if(sum>bound) bound=sum;
    }
    return bound;
}
constexpr int signed_bits(unsigned bound) {
    int bits=1;
    while(bound) {++bits;bound>>=1;}
    return bits;
}
template<int Bits> inline int64_t round_even(int64_t x) {
#pragma HLS INLINE
    // Arithmetic shift maps negative inputs to floor, including negative ties.
    const int64_t q=x >> Bits;
    const unsigned r=static_cast<uint64_t>(x) & ((1U << Bits)-1U);
    constexpr unsigned mid=1U << (Bits-1);
    return q + (r>mid || (r==mid && (q&1)));
}
inline int32_t sat32(int64_t v) {
#pragma HLS INLINE
    return v>INT32_MAX ? INT32_MAX : v<INT32_MIN ? INT32_MIN : static_cast<int32_t>(v);
}
template<int L> inline bool step(int32_t v,int16_t& state) {
#pragma HLS INLINE
    static_assert(direct_weights::beta[L]==28824, "Update exact leak decomposition if beta changes");
    // 28824 = 32768 - 4096 + 128 + 32 - 8.
    const ap_int<31> x=state;
    const ap_int<31> hi=(x<<15)-(x<<12);
    const ap_int<31> lo=(x<<7)+(x<<5)-(x<<3);
    const int32_t product=(hi+lo).to_int();
    const int64_t s=round_even<4>(static_cast<int64_t>(v)+round_even<11>(product));
    const int16_t q=s>INT16_MAX ? INT16_MAX : s<INT16_MIN ? INT16_MIN : static_cast<int16_t>(s);
    const bool spike=static_cast<int>(q)*16>=threshold[L];
    state=spike ? 0 : q;
    return spike;
}

// ============================================================================
// WEIGHT TABLES
// ============================================================================
// Input layer parallelism: M neurons (= M DSP48) per clock. M must divide 20
// because neurons 0-19 read gyro channels 0-2 and neurons 20-39 read channels 3-5.
// The first layer reads signed Q12 samples, so it needs real multiplications and is the
// only stage that uses DSPs; its clock count scales with 1/M. Out of context after
// place and route, RTL co-simulation of the same 12 recorded windows:
//   M=10: 10 DSP, 8,033 LUT, 25,443 to 35,143 clocks
//   M=5:   5 DSP, 7,304 LUT, 43,968 clocks (always bound by the first layer)
constexpr int M=10;
static_assert((N/M&(N/M-1))==0, "The first-layer group counter wraps by itself, so N/M must be a power of two");

// Two neural ticks use the same physical sample. Adjacent taps on a
// repeated sample can be combined before inference, without rounding.
struct PairedWeights {
    int16_t v[2][N/M*15][M];   // [tick parity][tile = group*15 + feature][lane]
    constexpr PairedWeights():v{} {
        for(int p=0;p<2;++p) for(int n=0;n<N;++n)
            for(int k=0;k<5;++k) for(int c=0;c<3;++c) {
                const int h=p ? (k==0 ? 0 : 2*k-1) : 2*k;
                const bool pair=p ? k!=0 : k!=4;
                v[p][(n/M)*15+3*k+c][n%M]=a_w[n][3*h+c]+(pair ? a_w[n][3*(h+1)+c] : 0);
            }
    }
};
static_assert(weight_bound(a_w)<=32767, "Combined first-layer weights must fit int16_t");
static constexpr PairedWeights paired_weights{};

// Input-layer bias in the same [group][lane] order, so each lane's bias address is the group alone.
struct InputBias {
    int32_t v[N/M][M];
    constexpr InputBias():v{} {
        for(int n=0;n<N;++n) v[n/M][n%M]=a_b[n];
    }
};
static constexpr InputBias input_bias{};

// The spike layers are event driven: one spike adds one weight COLUMN (the
// weights of every output neuron for that input), so the tables are stored
// transposed, v[input][output], and a spike reads all its outputs in one ROM word.
template<unsigned O,unsigned I> struct Columns {
    int16_t v[I][O];
    constexpr Columns(const int16_t (&w)[O][I]):v{} {
        for(unsigned o=0;o<O;++o) for(unsigned i=0;i<I;++i) v[i][o]=w[o][i];
    }
};
static constexpr Columns<N,N>   pointwise_columns(b_w);   // [40 inputs][40 outputs]
static constexpr Columns<N,N*7> dilated_columns(c_w);     // [7 taps * 40 inputs][40 outputs]
static constexpr Columns<5,N>   readout_columns(o_w);     // [40 inputs][5 classes]

// Remove the lowest set bit of `pending` and return its index. The recurrence
// is a 40-bit decrement and an AND; the index is encoded off that path.
inline ap_uint<6> pop_spike(Spikes& pending) {
#pragma HLS INLINE
    const Spikes rest=pending & Spikes(pending-1);
    const Spikes lowest=pending ^ rest;
    pending=rest;
    return ap_uint<6>(N-1-lowest.countLeadingZeros());
}

// ============================================================================
// STAGE 1: dense input layer (integer samples, no spikes yet)
// ============================================================================
// Signed Q12 samples are the only dense work of the network: 15 products per
// neuron per tick, M neurons (= M DSP48) in parallel. One weight ROM word holds
// the M lane weights of a tile, so the ROM address is the loop counter itself.
void first(hls::stream<snn::Sample>& samples,hls::stream<Spikes>& out) {
#pragma HLS INLINE off
#pragma HLS ARRAY_RESHAPE variable=paired_weights.v complete dim=3
#pragma HLS ARRAY_PARTITION variable=input_bias.v complete dim=2
    // Five physical samples cover the nine neural ticks of the first convolution.
    int16_t hist[5][6]={}, state[N]={};
#pragma HLS ARRAY_PARTITION variable=hist complete dim=0
#pragma HLS ARRAY_PARTITION variable=state cyclic factor=M
    for(int t=0;t<D;++t) {
        if ((t&1)==0) {
            const snn::Sample sample=samples.read();
            for(int k=0;k<4;++k) {
#pragma HLS UNROLL
                for(int j=0;j<6;++j) {
#pragma HLS UNROLL
                    hist[k][j]=hist[k+1][j];
                }
            }
            for(int j=0;j<6;++j) {
#pragma HLS UNROLL
                const int lane=(j+3)%6;
                const ap_int<16> field=sample.range(16*lane+15,16*lane);
                hist[4][j]=field.to_int();
            }
        }
        constexpr int W=signed_bits(weight_bound(a_w))+15;
        ap_int<W> dot[M];
#pragma HLS ARRAY_PARTITION variable=dot complete
        int32_t drives[N/M][M];
#pragma HLS ARRAY_PARTITION variable=drives complete dim=2
        ap_uint<4> f=0;
        ap_uint<signed_bits(N/M-1)-1> g=0;   // group 0..N/M-1, wraps to 0 after the last one
        for(int tile=0;tile<N/M*15;++tile) {
#pragma HLS LOOP_FLATTEN off
#pragma HLS PIPELINE II=1
            const int k=f.to_uint()/3;
            const int16_t x=hist[k][f.to_uint()%3+(g>=N/M/2 ? 3 : 0)];
            for(int l=0;l<M;++l) {
#pragma HLS UNROLL
                const int32_t product=static_cast<int32_t>(x)*paired_weights.v[t&1][tile][l];
#pragma HLS BIND_OP variable=product op=mul impl=dsp latency=3
                const ap_int<W> sum=(f==0 ? ap_int<W>(0) : dot[l])+product;
#pragma HLS BIND_OP variable=sum op=add impl=fabric
                dot[l]=sum;
                if(f==14) drives[g.to_uint()][l]=sat32(round_even<12>(sum.to_int64())+input_bias.v[g.to_uint()][l]);
            }
            const bool last=f==14;
            g+=last;
            f=last ? ap_uint<4>(0) : ap_uint<4>(f+1);
        }
        Spikes s=0;
        for(int group=0;group<N/M;++group) {
#pragma HLS PIPELINE II=1
            unsigned mask=0;
            for(int l=0;l<M;++l) {
#pragma HLS UNROLL
                if(step<0>(drives[group][l],state[M*group+l])) mask|=1U<<l;
            }
            s|=static_cast<Spikes>(mask)<<(M*group);
        }
        out.write(s);
    }
}

// ============================================================================
// STAGE 2/3: event-driven spike layers (pointwise K=1, dilated K=7)
// ============================================================================
// Per tick the membrane drive of every output neuron is the sum of the weight
// columns of the input spikes inside the K taps (tap k looks (K-1-k)*Q ticks
// back). The loop below visits only those spikes: one spike per clock, all
// 40 outputs updated in parallel, plus one clock per tap to load its spike
// mask. Silent inputs cost nothing, so the latency follows the spike count.
// The sum is the same integer as the dense sum, so the scores do not change.
//
//   K  taps of the convolution       Q  dilation (ticks between taps)
//   L  layer index (threshold)       G  neurons whose LIF update runs per clock
template<int K,int Q,int L,int G>
void spike_layer(hls::stream<Spikes>& src,hls::stream<Spikes>& dst,
                 const int16_t (&columns)[K*N][N],const int32_t (&b)[N]) {
#pragma HLS INLINE off
#pragma HLS ARRAY_RESHAPE variable=columns complete dim=2
    static_assert(N%G==0,"Exact tiling required");
    constexpr int H=1+(K-1)*Q;
    // Shift register of the input spike masks, newest last. Tap k reads
    // history[k*Q]; before the window start the entries are zero, so those
    // taps contribute nothing.
    Spikes history[H];
#pragma HLS ARRAY_PARTITION variable=history complete
    for(int i=0;i<H;++i) {
#pragma HLS UNROLL
        history[i]=0;
    }
    int16_t state[N]={};
#pragma HLS ARRAY_PARTITION variable=state cyclic factor=G
    constexpr int W=signed_bits(L==1 ? weight_bound(b_w) : weight_bound(c_w));
    for(int t=0;t<D;++t) {
        for(int i=0;i<H-1;++i) {
#pragma HLS UNROLL
            history[i]=history[i+1];
        }
        history[H-1]=src.read();
        // -------- STEP 1: accumulate the weight column of every input spike --------
        ap_int<W> drive[N];
#pragma HLS ARRAY_PARTITION variable=drive complete
        for(int n=0;n<N;++n) {
#pragma HLS UNROLL
            drive[n]=0;
        }
        ap_uint<3> tap=0;
        ap_uint<9> row=0;
        Spikes pending=history[0];
        for(int i=0;i<K*N+K;++i) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=K max=K*N+K
            if(pending!=0) {
                const int16_t (&column)[N]=columns[row+pop_spike(pending)];
                for(int n=0;n<N;++n) {
#pragma HLS UNROLL
                    drive[n]+=column[n];
                }
            } else if(tap==K-1) {
                break;
            } else {
                ++tap;
                row+=N;
                pending=history[tap.to_uint()*Q];
            }
        }
        // -------- STEP 2: leak, threshold and reset G neurons per clock --------
        Spikes s=0;
        for(int group=0;group<N/G;++group) {
#pragma HLS LOOP_FLATTEN off
#pragma HLS PIPELINE II=1
            unsigned mask=0;
            for(int l=0;l<G;++l) {
#pragma HLS UNROLL
                const int neuron=G*group+l;
                const int32_t input=sat32(static_cast<int64_t>(drive[neuron].to_int())+b[neuron]);
                if(step<L>(input,state[neuron])) mask|=1U<<l;
            }
            s|=static_cast<Spikes>(mask)<<(G*group);
        }
        dst.write(s);
    }
}

// ============================================================================
// STAGE 4: weighted spike read-out, summed over the window
// ============================================================================
// Per tick: add the class weights of the spiking neurons (one spike per clock),
// add the class bias (saturated to 32 bits) and accumulate into 64-bit window sums.
// The final class scores are the window sums saturated to 32 bits.
void readout(hls::stream<Spikes>& src,int32_t scores[5]) {
#pragma HLS INLINE off
#pragma HLS ARRAY_RESHAPE variable=readout_columns.v complete dim=2
    int64_t sums[5]={};
#pragma HLS ARRAY_PARTITION variable=sums complete
    for(int t=0;t<D;++t) {
        Spikes pending=src.read();
        int32_t dot[5]={};
#pragma HLS ARRAY_PARTITION variable=dot complete
        for(int i=0;i<N;++i) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=0 max=N
            if(pending==0) break;
            const ap_uint<6> neuron=pop_spike(pending);
            for(int c=0;c<5;++c) {
#pragma HLS UNROLL
                dot[c]+=readout_columns.v[neuron][c];
            }
        }
        for(int c=0;c<5;++c) {
#pragma HLS UNROLL
            sums[c]+=sat32(static_cast<int64_t>(dot[c])+o_b[c]);
        }
    }
    for(int c=0;c<5;++c) {
#pragma HLS UNROLL
        scores[c]=sat32(sums[c]);
    }
}

// ============================================================================
// TOP: the four stages run as one dataflow, one spike mask per tick
// ============================================================================
void infer(hls::stream<snn::Sample>& samples,int32_t scores[5]) {
#pragma HLS INLINE off
#pragma HLS DATAFLOW
    hls::stream<Spikes> a,b,c;
#pragma HLS STREAM variable=a depth=8
#pragma HLS STREAM variable=b depth=8
#pragma HLS STREAM variable=c depth=8
    first(samples,a);
    spike_layer<1,1,1,4>(a,b,pointwise_columns.v,b_b);
    spike_layer<7,3,2,10>(b,c,dilated_columns.v,c_b);
    readout(c,scores);
}
// Compare fixed lanes in separate registered stages. Strict greater-than
// preserves the lowest-index winner on ties.
struct Candidate {
    int32_t score;
    ap_uint<3> index;
};
Candidate select_best(Candidate a, Candidate b) {
#pragma HLS INLINE off
#pragma HLS PIPELINE II=1
#pragma HLS LATENCY min=2
    return b.score > a.score ? b : a;
}
ap_uint<3> winner(const int32_t scores[5]) {
#pragma HLS INLINE off
    const Candidate best01 = select_best({scores[0],0}, {scores[1],1});
    const Candidate best23 = select_best({scores[2],2}, {scores[3],3});
    const Candidate best03 = select_best(best01,best23);
    return select_best(best03,{scores[4],4}).index;
}
}

void SNN(hls::stream<snn::Sample>& samples,hls::stream<snn::Result>& results) {
#pragma HLS INTERFACE axis port=samples
#pragma HLS INTERFACE axis port=results
#pragma HLS INTERFACE ap_ctrl_hs port=return
    int32_t scores[5];
#pragma HLS ARRAY_PARTITION variable=scores complete
    infer(samples,scores);
    snn::Result packed=0;
    for(int c=0;c<5;++c) packed.range(32*c+31,32*c)=ap_int<32>(scores[c]);
    packed.range(167,160)=winner(scores);
    results.write(packed);
}

void SNNClassify(hls::stream<snn::Sample>& samples,ap_uint<3>& prediction) {
#pragma HLS INTERFACE axis port=samples
#pragma HLS INTERFACE ap_vld port=prediction register
#pragma HLS INTERFACE ap_ctrl_none port=return
    int32_t scores[5];
#pragma HLS ARRAY_PARTITION variable=scores complete
    infer(samples,scores);
    prediction=winner(scores);
}

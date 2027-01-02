// Native DG sources and loads. The sparse lifts contain one entry per
// distinct destination, including where several launch triangles meet.
#include <metal_stdlib>
using namespace metal;

kernel void native_port_lift(device const int *ids, device const float *weights,
                             device float *rhs, device const float *feedback,
                             constant float &drive, constant float &gain,
                             uint i [[thread_position_in_grid]])
{
    rhs[ids[i]] += weights[i] * (drive - gain * feedback[0]);
}

inline float2 pole_product(float2 a, float2 b)
{
    return float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

// One invocation per terminal. A complex pole and its residue occupy one
// float4. Form the current from the old states before advancing any pole.
kernel void native_network_stage(device const float *voltage, device const float *free_rate,
                                 device const float4 *coeff, device float2 *state,
                                 device float2 *residual, device float *current,
                                 constant int &poles, constant float &conductance,
                                 constant float &capacitance, constant float &beta,
                                 constant float &source, constant float &source_rate,
                                 constant float &a, constant float &b, constant float &h)
{
    float u = voltage[0] - source;
    float memory = 0.0f;
    for (int k = 0; k < poles; ++k)
        memory += state[k].x;
    current[0] = (conductance * u + memory + capacitance * (free_rate[0] - source_rate))
                 / (1 + beta * capacitance);
    if (h == 0.0f) return;
    for (int k = 0; k < poles; ++k) {
        float4 c = coeff[k];
        residual[k] = a * residual[k] + h * (pole_product(c.xy, state[k]) + c.zw * u);
        state[k] += b * residual[k];
    }
}

// Verlet eliminates the midpoint gap voltage and the pole currents together.
// Here the coefficient pairs are the precomputed midpoint factors a and b.
kernel void native_network_midpoint(device const float *voltage, device const float *free_rate,
                                    device const float4 *coeff, device float2 *state,
                                    device float *current, constant int &poles,
                                    constant float &y, constant float &c, constant float &d,
                                    constant float &beta, constant float &half_step,
                                    constant float &source, constant float &source_rate)
{
    float u = voltage[0] - source;
    float memory = 0.0f;
    for (int k = 0; k < poles; ++k)
        memory += pole_product(coeff[k].xy, state[k]).x;
    current[0] = (y * u + memory + d * free_rate[0] - c * source_rate) / (1 + d * beta);
    u += half_step * (free_rate[0] - beta * current[0]);
    for (int k = 0; k < poles; ++k) {
        float4 ab = coeff[k];
        state[k] = 2 * (pole_product(ab.xy, state[k]) + ab.zw * u) - state[k];
    }
}

// Evaluate a retarded TF/SF trace at an RK stage (step == 0) or average it
// over one fine interval. Times are measured in waveform sample spacings.
kernel void dgtd_incident_trace(device const float2 *delays, device const float *table,
                                device float *samples, constant int &count,
                                constant float &span, constant float &span_frac,
                                constant float &time, constant float &time_frac,
                                constant float &step, uint i [[thread_position_in_grid]])
{
    float j = time - delays[i].x;
    float a = time_frac - delays[i].y;
    if (a < 0) {
        j -= 1;
        a += 1;
    }
    float remaining = (span - j) + (span_frac - a);
    samples[i] = 0.0f;
    if (remaining < 0 || j >= count - 1) return;
    float skipped = 0.0f;
    if (j < 0) {
        if (step == 0) return;
        skipped = -j - a;
        j = a = 0.0f;
    }
    int k = int(j);
    float v = table[k], next = table[k + 1];
    if (step == 0) {
        samples[i] = v + a * (next - v);
        return;
    }
    // Clip to the active gate and split the integral at the next knot.
    float width = min(step, remaining) - skipped;
    if (width <= 0) return;
    float first = min(width, 1.0f - a), last = width - first;
    float integral = first * (v + (a + 0.5f * first) * (next - v));
    if (last > 0 && k + 2 < count)
        integral += last * (next + 0.5f * last * (table[k + 2] - next));
    samples[i] = integral / step;
}

kernel void dgtd_tfsf_lift(device const int *ids, device const float *values,
                           device float *rhs, uint i [[thread_position_in_grid]])
{
    rhs[ids[i]] += values[i];
}

// Interpolate the independent real aperture signals and lift straight into
// the physical rows of the current tier. Each destination occurs only once.
kernel void planar_port(device const int *ids, device const float *basis,
                        device const float *signals, device float *rhs,
                        constant int &width, constant int &rank, constant int &samples,
                        constant int &index, constant float &fraction,
                        uint i [[thread_position_in_grid]])
{
    int first = index * rank, next = min(index + 1, samples - 1) * rank;
    float sum = 0.0f;
    for (int j = 0; j < rank; ++j) {
        float a = signals[first + j];
        float drive = a + fraction * (signals[next + j] - a);
        sum += basis[j * width + i] * drive;
    }
    rhs[ids[i]] += sum;
}

// The forward and reflected parts of a layered wave no longer have one
// impedance. Interpolate E and H independently on their common causal grid.
kernel void dgtd_profile_trace(device const float2 *delays, device const float *table,
                               device float *samples, constant int &count,
                               constant int &width, constant float &time,
                               constant float &fraction, constant float &step,
                               uint i [[thread_position_in_grid]])
{
    float2 delay = delays[i / 2];
    int j = int(time - delay.x);
    float a = fraction - delay.y;
    if (a < 0) { a += 1; --j; }
    samples[i] = 0;
    if (j >= count) return;
    if (step == 0) {
        if (j < 0) return;
        if (j == count - 1) {
            if (a == 0) samples[i] = table[j * width + i];
            return;
        }
        float v = table[j * width + i];
        samples[i] = v + a * (table[(j + 1) * width + i] - v);
        return;
    }
    // Integrate every intersected linear piece. Outside the table the
    // field is zero, and the denominator remains the full shear interval.
    float left = j < 0 ? 0.0f : a;
    float end = step + a + min(j, 0);
    float total = 0;
    for (j = max(j, 0); j < count - 1 && end > left; ++j) {
        float right = min(1.0f, end);
        float v = table[j * width + i];
        float delta = table[(j + 1) * width + i] - v;
        total += (right - left) * (v + 0.5f * (left + right) * delta);
        left = 0;
        end -= 1;
    }
    samples[i] = total / step;
}

kernel void dgtd_select_drive(device float *row, device const float *block,
                              constant int &start, uint i [[thread_position_in_grid]])
{
    row[i] = block[start + i];
}

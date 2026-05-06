use rustfft::FftPlanner;
use rustfft::num_complex::Complex;

use crate::audio::WHISPER_SAMPLE_RATE;

pub const WHISPER_CHUNK_SECONDS: usize = 30;
pub const WHISPER_CHUNK_SAMPLES: usize = WHISPER_SAMPLE_RATE as usize * WHISPER_CHUNK_SECONDS;
pub const WHISPER_FEATURE_FRAMES: usize = 3000;
const N_FFT: usize = 400;
const HOP_LENGTH: usize = 160;

pub fn log_mel_spectrogram(samples: &[f32], mel_bins: usize) -> Vec<f32> {
    let mut audio = vec![0.0_f32; WHISPER_CHUNK_SAMPLES + N_FFT];
    let copy_len = samples.len().min(WHISPER_CHUNK_SAMPLES);
    audio[..copy_len].copy_from_slice(&samples[..copy_len]);

    let window = hann_window(N_FFT);
    let filters = mel_filter_bank(mel_bins, N_FFT / 2 + 1, WHISPER_SAMPLE_RATE);
    let mut planner = FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(N_FFT);
    let mut fft_buffer = vec![Complex::default(); N_FFT];
    let mut features = vec![0.0_f32; mel_bins * WHISPER_FEATURE_FRAMES];

    for frame_index in 0..WHISPER_FEATURE_FRAMES {
        let start = frame_index * HOP_LENGTH;
        for i in 0..N_FFT {
            fft_buffer[i] = Complex {
                re: audio[start + i] * window[i],
                im: 0.0,
            };
        }
        fft.process(&mut fft_buffer);

        let power: Vec<f32> = fft_buffer[..(N_FFT / 2 + 1)]
            .iter()
            .map(|value| value.norm_sqr())
            .collect();

        for mel in 0..mel_bins {
            let energy = filters[mel]
                .iter()
                .zip(power.iter())
                .map(|(weight, power)| weight * power)
                .sum::<f32>()
                .max(1.0e-10);
            features[mel * WHISPER_FEATURE_FRAMES + frame_index] = energy.log10();
        }
    }

    let max_value = features.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    for value in &mut features {
        *value = ((*value).max(max_value - 8.0) + 4.0) / 4.0;
    }

    features
}

fn hann_window(size: usize) -> Vec<f32> {
    (0..size)
        .map(|i| {
            let phase = std::f32::consts::TAU * i as f32 / size as f32;
            0.5 - 0.5 * phase.cos()
        })
        .collect()
}

fn mel_filter_bank(mels: usize, bins: usize, sample_rate: u32) -> Vec<Vec<f32>> {
    let min_mel = hz_to_mel(0.0);
    let max_mel = hz_to_mel(sample_rate as f32 / 2.0);
    let mel_points: Vec<f32> = (0..mels + 2)
        .map(|i| min_mel + (max_mel - min_mel) * i as f32 / (mels + 1) as f32)
        .map(mel_to_hz)
        .collect();

    let fft_bins: Vec<usize> = mel_points
        .iter()
        .map(|hz| ((N_FFT + 1) as f32 * hz / sample_rate as f32).floor() as usize)
        .map(|bin| bin.min(bins - 1))
        .collect();

    let mut filters = vec![vec![0.0; bins]; mels];
    for mel in 0..mels {
        let left = fft_bins[mel];
        let center = fft_bins[mel + 1].max(left + 1);
        let right = fft_bins[mel + 2].max(center + 1);

        let row = &mut filters[mel];
        for (bin, weight) in row.iter_mut().enumerate().take(center.min(bins)).skip(left) {
            *weight = (bin - left) as f32 / (center - left) as f32;
        }
        for (bin, weight) in row
            .iter_mut()
            .enumerate()
            .take(right.min(bins))
            .skip(center)
        {
            *weight = (right - bin) as f32 / (right - center) as f32;
        }
    }

    filters
}

fn hz_to_mel(hz: f32) -> f32 {
    2595.0 * (1.0 + hz / 700.0).log10()
}

fn mel_to_hz(mel: f32) -> f32 {
    700.0 * (10_f32.powf(mel / 2595.0) - 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn log_mel_has_expected_shape_and_finite_values() {
        let audio = vec![0.0; WHISPER_SAMPLE_RATE as usize];
        let features = log_mel_spectrogram(&audio, 80);
        assert_eq!(features.len(), 80 * WHISPER_FEATURE_FRAMES);
        assert!(features.iter().all(|value| value.is_finite()));
    }

    #[test]
    fn large_v3_feature_size_is_supported() {
        let features = log_mel_spectrogram(&[], 128);
        assert_eq!(features.len(), 128 * WHISPER_FEATURE_FRAMES);
    }
}

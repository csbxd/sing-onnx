use std::ffi::{CStr, CString};
use std::path::{Path, PathBuf};
use std::ptr;
use std::slice;

use ffmpeg_sys_next as ffi;

use crate::error::{Result, SingOnnxError};

pub const WHISPER_SAMPLE_RATE: u32 = 16_000;

#[derive(Debug, Clone)]
pub struct AudioBuffer {
    pub samples: Vec<f32>,
    pub sample_rate: u32,
}

impl AudioBuffer {
    pub fn duration_seconds(&self) -> f32 {
        self.samples.len() as f32 / self.sample_rate as f32
    }
}

pub fn decode_file_to_mono_16k(path: impl AsRef<Path>) -> Result<AudioBuffer> {
    let path = path.as_ref();
    let path_c = CString::new(path.to_string_lossy().as_bytes())
        .map_err(|err| SingOnnxError::Ffmpeg(err.to_string()))?;

    unsafe {
        let format_context = FormatContext::open(&path_c)?;
        check(ffi::avformat_find_stream_info(
            format_context.0,
            ptr::null_mut(),
        ))?;

        let mut decoder: *const ffi::AVCodec = ptr::null();
        let stream_index = ffi::av_find_best_stream(
            format_context.0,
            ffi::AVMediaType::AVMEDIA_TYPE_AUDIO,
            -1,
            -1,
            &mut decoder,
            0,
        );
        if stream_index < 0 {
            return Err(SingOnnxError::AudioStreamNotFound(path.to_path_buf()));
        }

        let stream = *(*format_context.0).streams.add(stream_index as usize);
        if decoder.is_null() {
            decoder = ffi::avcodec_find_decoder((*(*stream).codecpar).codec_id);
        }
        if decoder.is_null() {
            return Err(SingOnnxError::Ffmpeg(
                "no decoder found for audio stream".to_owned(),
            ));
        }

        let codec_context = CodecContext::open(decoder, (*stream).codecpar)?;
        let mut resampler = Resampler::new();
        let packet = Packet::new()?;
        let mut samples = Vec::new();

        loop {
            let read = ffi::av_read_frame(format_context.0, packet.0);
            if read < 0 {
                break;
            }
            if (*packet.0).stream_index == stream_index {
                send_packet(codec_context.0, packet.0)?;
                receive_frames(codec_context.0, &mut resampler, &mut samples)?;
            }
            ffi::av_packet_unref(packet.0);
        }

        send_packet(codec_context.0, ptr::null())?;
        receive_frames(codec_context.0, &mut resampler, &mut samples)?;
        resampler.flush(&mut samples)?;

        Ok(AudioBuffer {
            samples,
            sample_rate: WHISPER_SAMPLE_RATE,
        })
    }
}

pub fn ensure_supported_input(path: impl AsRef<Path>) -> Result<PathBuf> {
    let path = path.as_ref();
    if !path.exists() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            format!("audio file not found: {}", path.display()),
        )
        .into());
    }
    Ok(path.to_path_buf())
}

unsafe fn send_packet(
    codec_context: *mut ffi::AVCodecContext,
    packet: *const ffi::AVPacket,
) -> Result<()> {
    // SAFETY: `codec_context` is an open decoder context and `packet` is either
    // a valid packet from libavformat or NULL to flush the decoder.
    let ret = unsafe { ffi::avcodec_send_packet(codec_context, packet) };
    if ret < 0 && ret != -ffi::EAGAIN {
        return Err(ffmpeg_error(ret));
    }
    Ok(())
}

unsafe fn receive_frames(
    codec_context: *mut ffi::AVCodecContext,
    resampler: &mut Resampler,
    samples: &mut Vec<f32>,
) -> Result<()> {
    let frame = unsafe { Frame::new()? };
    loop {
        // SAFETY: `frame` is allocated and owned here; FFmpeg writes decoded
        // frame references into it and unrefs it on subsequent calls.
        let ret = unsafe { ffi::avcodec_receive_frame(codec_context, frame.0) };
        if ret < 0 {
            break;
        }
        unsafe { convert_frame(resampler, frame.0, samples)? };
        // SAFETY: The frame remains allocated and is ready for reuse.
        unsafe { ffi::av_frame_unref(frame.0) };
    }
    Ok(())
}

unsafe fn convert_frame(
    resampler: &mut Resampler,
    input: *mut ffi::AVFrame,
    samples: &mut Vec<f32>,
) -> Result<()> {
    unsafe { resampler.ensure_configured_for_frame(input, samples)? };
    let delay = resampler.delay();
    let out_samples = output_sample_capacity(
        unsafe { (*input).nb_samples }.max(0) as usize,
        unsafe { (*input).sample_rate }.max(1) as u32,
        WHISPER_SAMPLE_RATE,
        delay,
    );
    let output = unsafe { Frame::new_audio_f32_mono(out_samples)? };
    let written = unsafe {
        convert_resampled_samples(
            resampler.as_mut_ptr(),
            output.0,
            out_samples,
            input_frame_data(input),
            (*input).nb_samples.max(0),
        )?
    };
    unsafe {
        (*output.0).nb_samples = written;
    }
    unsafe { append_output_samples(output.0, samples) };
    Ok(())
}

unsafe fn convert_resampled_samples(
    resampler: *mut ffi::SwrContext,
    output: *mut ffi::AVFrame,
    output_capacity: usize,
    input_data: *const *const u8,
    input_samples: i32,
) -> Result<i32> {
    let mut output_data = [unsafe { (*output).data[0] }];
    let written = unsafe {
        ffi::swr_convert(
            resampler,
            output_data.as_mut_ptr(),
            output_capacity as i32,
            input_data,
            input_samples,
        )
    };
    if written < 0 {
        return Err(ffmpeg_error(written));
    }
    Ok(written)
}

unsafe fn ensure_frame_channel_layout(frame: *mut ffi::AVFrame) {
    if unsafe { ffi::av_channel_layout_check(&(*frame).ch_layout) } > 0 {
        return;
    }
    let channels = unsafe { (*frame).ch_layout.nb_channels }.max(1);
    unsafe {
        ffi::av_channel_layout_default(&mut (*frame).ch_layout, channels);
    }
}

unsafe fn input_frame_data(frame: *mut ffi::AVFrame) -> *const *const u8 {
    let extended_data = unsafe { (*frame).extended_data };
    if extended_data.is_null() {
        unsafe { (*frame).data.as_ptr() as *const *const u8 }
    } else {
        extended_data as *const *const u8
    }
}

unsafe fn append_output_samples(frame: *mut ffi::AVFrame, samples: &mut Vec<f32>) {
    let count = unsafe { (*frame).nb_samples }.max(0) as usize;
    if count == 0 {
        return;
    }
    let data = unsafe { (*frame).data[0] as *const f32 };
    if data.is_null() {
        return;
    }
    samples.extend_from_slice(unsafe { slice::from_raw_parts(data, count) });
}

fn output_sample_capacity(input_samples: usize, src_rate: u32, dst_rate: u32, delay: i64) -> usize {
    let ratio = dst_rate as f64 / src_rate.max(1) as f64;
    ((input_samples as f64 * ratio).ceil() as usize)
        .saturating_add(usize::try_from(delay.max(0)).unwrap_or_default())
        .saturating_add(256)
        .max(1)
}

fn sample_format_from_i32(value: i32) -> Result<ffi::AVSampleFormat> {
    match value {
        value if value == ffi::AVSampleFormat::AV_SAMPLE_FMT_U8 as i32 => {
            Ok(ffi::AVSampleFormat::AV_SAMPLE_FMT_U8)
        }
        value if value == ffi::AVSampleFormat::AV_SAMPLE_FMT_S16 as i32 => {
            Ok(ffi::AVSampleFormat::AV_SAMPLE_FMT_S16)
        }
        value if value == ffi::AVSampleFormat::AV_SAMPLE_FMT_S32 as i32 => {
            Ok(ffi::AVSampleFormat::AV_SAMPLE_FMT_S32)
        }
        value if value == ffi::AVSampleFormat::AV_SAMPLE_FMT_FLT as i32 => {
            Ok(ffi::AVSampleFormat::AV_SAMPLE_FMT_FLT)
        }
        value if value == ffi::AVSampleFormat::AV_SAMPLE_FMT_DBL as i32 => {
            Ok(ffi::AVSampleFormat::AV_SAMPLE_FMT_DBL)
        }
        value if value == ffi::AVSampleFormat::AV_SAMPLE_FMT_U8P as i32 => {
            Ok(ffi::AVSampleFormat::AV_SAMPLE_FMT_U8P)
        }
        value if value == ffi::AVSampleFormat::AV_SAMPLE_FMT_S16P as i32 => {
            Ok(ffi::AVSampleFormat::AV_SAMPLE_FMT_S16P)
        }
        value if value == ffi::AVSampleFormat::AV_SAMPLE_FMT_S32P as i32 => {
            Ok(ffi::AVSampleFormat::AV_SAMPLE_FMT_S32P)
        }
        value if value == ffi::AVSampleFormat::AV_SAMPLE_FMT_FLTP as i32 => {
            Ok(ffi::AVSampleFormat::AV_SAMPLE_FMT_FLTP)
        }
        value if value == ffi::AVSampleFormat::AV_SAMPLE_FMT_DBLP as i32 => {
            Ok(ffi::AVSampleFormat::AV_SAMPLE_FMT_DBLP)
        }
        value if value == ffi::AVSampleFormat::AV_SAMPLE_FMT_S64 as i32 => {
            Ok(ffi::AVSampleFormat::AV_SAMPLE_FMT_S64)
        }
        value if value == ffi::AVSampleFormat::AV_SAMPLE_FMT_S64P as i32 => {
            Ok(ffi::AVSampleFormat::AV_SAMPLE_FMT_S64P)
        }
        _ => Err(SingOnnxError::Ffmpeg(format!(
            "decoded audio frame has unsupported sample format {value}"
        ))),
    }
}

struct FormatContext(*mut ffi::AVFormatContext);

impl FormatContext {
    unsafe fn open(path: &CStr) -> Result<Self> {
        let mut context = ptr::null_mut();
        check(unsafe {
            ffi::avformat_open_input(
                &mut context,
                path.as_ptr(),
                ptr::null_mut(),
                ptr::null_mut(),
            )
        })?;
        Ok(Self(context))
    }
}

impl Drop for FormatContext {
    fn drop(&mut self) {
        unsafe {
            ffi::avformat_close_input(&mut self.0);
        }
    }
}

struct CodecContext(*mut ffi::AVCodecContext);

impl CodecContext {
    unsafe fn open(
        decoder: *const ffi::AVCodec,
        parameters: *const ffi::AVCodecParameters,
    ) -> Result<Self> {
        let context = unsafe { ffi::avcodec_alloc_context3(decoder) };
        if context.is_null() {
            return Err(SingOnnxError::Ffmpeg(
                "failed to allocate decoder context".to_owned(),
            ));
        }
        check(unsafe { ffi::avcodec_parameters_to_context(context, parameters) })?;
        check(unsafe { ffi::avcodec_open2(context, decoder, ptr::null_mut()) })?;
        Ok(Self(context))
    }
}

impl Drop for CodecContext {
    fn drop(&mut self) {
        unsafe {
            ffi::avcodec_free_context(&mut self.0);
        }
    }
}

struct Packet(*mut ffi::AVPacket);

impl Packet {
    unsafe fn new() -> Result<Self> {
        let packet = unsafe { ffi::av_packet_alloc() };
        if packet.is_null() {
            return Err(SingOnnxError::Ffmpeg(
                "failed to allocate packet".to_owned(),
            ));
        }
        Ok(Self(packet))
    }
}

impl Drop for Packet {
    fn drop(&mut self) {
        unsafe {
            ffi::av_packet_free(&mut self.0);
        }
    }
}

struct Frame(*mut ffi::AVFrame);

impl Frame {
    unsafe fn new() -> Result<Self> {
        let frame = unsafe { ffi::av_frame_alloc() };
        if frame.is_null() {
            return Err(SingOnnxError::Ffmpeg("failed to allocate frame".to_owned()));
        }
        Ok(Self(frame))
    }

    unsafe fn new_audio_f32_mono(samples: usize) -> Result<Self> {
        let frame = unsafe { Self::new()? };
        unsafe {
            (*frame.0).format = ffi::AVSampleFormat::AV_SAMPLE_FMT_FLT as i32;
            (*frame.0).sample_rate = WHISPER_SAMPLE_RATE as i32;
            (*frame.0).nb_samples = samples as i32;
            ffi::av_channel_layout_default(&mut (*frame.0).ch_layout, 1);
        }
        check(unsafe { ffi::av_frame_get_buffer(frame.0, 0) })?;
        Ok(frame)
    }
}

impl Drop for Frame {
    fn drop(&mut self) {
        unsafe {
            ffi::av_frame_free(&mut self.0);
        }
    }
}

struct AudioFormat {
    sample_rate: i32,
    sample_format: ffi::AVSampleFormat,
    channel_layout: ChannelLayout,
}

impl AudioFormat {
    unsafe fn from_frame(frame: *mut ffi::AVFrame) -> Result<Self> {
        unsafe { ensure_frame_channel_layout(frame) };
        let sample_rate = unsafe { (*frame).sample_rate };
        if sample_rate <= 0 {
            return Err(SingOnnxError::Ffmpeg(
                "decoded audio frame has an invalid sample rate".to_owned(),
            ));
        }
        Ok(Self {
            sample_rate,
            sample_format: sample_format_from_i32(unsafe { (*frame).format })?,
            channel_layout: unsafe { ChannelLayout::copy_from(&(*frame).ch_layout)? },
        })
    }

    unsafe fn matches_frame(&self, frame: *mut ffi::AVFrame) -> bool {
        unsafe { ensure_frame_channel_layout(frame) };
        unsafe {
            (*frame).sample_rate == self.sample_rate
                && (*frame).format == self.sample_format as i32
                && ffi::av_channel_layout_compare(self.channel_layout.as_ptr(), &(*frame).ch_layout)
                    == 0
        }
    }
}

struct ChannelLayout(ffi::AVChannelLayout);

impl ChannelLayout {
    unsafe fn default_for_channels(channels: i32) -> Self {
        let mut layout = unsafe { std::mem::zeroed::<ffi::AVChannelLayout>() };
        unsafe {
            ffi::av_channel_layout_default(&mut layout, channels.max(1));
        }
        Self(layout)
    }

    unsafe fn copy_from(layout: *const ffi::AVChannelLayout) -> Result<Self> {
        let mut copy = unsafe { std::mem::zeroed::<ffi::AVChannelLayout>() };
        check(unsafe { ffi::av_channel_layout_copy(&mut copy, layout) })?;
        Ok(Self(copy))
    }

    fn as_ptr(&self) -> *const ffi::AVChannelLayout {
        &self.0
    }
}

impl Drop for ChannelLayout {
    fn drop(&mut self) {
        unsafe {
            ffi::av_channel_layout_uninit(&mut self.0);
        }
    }
}

struct Resampler {
    swr: *mut ffi::SwrContext,
    input: Option<AudioFormat>,
}

impl Resampler {
    fn new() -> Self {
        Self {
            swr: ptr::null_mut(),
            input: None,
        }
    }

    unsafe fn ensure_configured_for_frame(
        &mut self,
        frame: *mut ffi::AVFrame,
        samples: &mut Vec<f32>,
    ) -> Result<()> {
        unsafe { ensure_frame_channel_layout(frame) };
        if self
            .input
            .as_ref()
            .is_some_and(|input| unsafe { input.matches_frame(frame) })
        {
            return Ok(());
        }

        self.flush(samples)?;
        let input = unsafe { AudioFormat::from_frame(frame)? };
        unsafe { self.configure(&input)? };
        self.input = Some(input);
        Ok(())
    }

    unsafe fn configure(&mut self, input: &AudioFormat) -> Result<()> {
        let dst_layout = unsafe { ChannelLayout::default_for_channels(1) };
        let ret = unsafe {
            ffi::swr_alloc_set_opts2(
                &mut self.swr,
                dst_layout.as_ptr(),
                ffi::AVSampleFormat::AV_SAMPLE_FMT_FLT,
                WHISPER_SAMPLE_RATE as i32,
                input.channel_layout.as_ptr(),
                input.sample_format,
                input.sample_rate,
                0,
                ptr::null_mut(),
            )
        };
        check(ret)?;
        check(unsafe { ffi::swr_init(self.swr) })?;
        Ok(())
    }

    fn delay(&self) -> i64 {
        if self.swr.is_null() {
            return 0;
        }
        unsafe { ffi::swr_get_delay(self.swr, WHISPER_SAMPLE_RATE as i64) }.max(0)
    }

    fn as_mut_ptr(&mut self) -> *mut ffi::SwrContext {
        self.swr
    }

    fn flush(&mut self, samples: &mut Vec<f32>) -> Result<()> {
        if self.swr.is_null() {
            return Ok(());
        }
        loop {
            let delay = self.delay();
            if delay <= 0 {
                break;
            }
            let output = unsafe { Frame::new_audio_f32_mono(delay as usize)? };
            let written = unsafe {
                convert_resampled_samples(self.swr, output.0, delay as usize, ptr::null(), 0)?
            };
            unsafe {
                (*output.0).nb_samples = written;
            }
            if written <= 0 {
                break;
            }
            unsafe { append_output_samples(output.0, samples) };
        }
        Ok(())
    }
}

impl Drop for Resampler {
    fn drop(&mut self) {
        unsafe {
            ffi::swr_free(&mut self.swr);
        }
    }
}

fn check(code: i32) -> Result<()> {
    if code < 0 {
        Err(ffmpeg_error(code))
    } else {
        Ok(())
    }
}

fn ffmpeg_error(code: i32) -> SingOnnxError {
    let mut buffer = [0 as libc::c_char; ffi::AV_ERROR_MAX_STRING_SIZE];
    unsafe {
        if ffi::av_strerror(code, buffer.as_mut_ptr(), buffer.len()) == 0 {
            let message = CStr::from_ptr(buffer.as_ptr()).to_string_lossy();
            return SingOnnxError::Ffmpeg(message.into_owned());
        }
    }
    SingOnnxError::Ffmpeg(format!("ffmpeg error code {code}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn output_capacity_handles_downsample_and_upsample() {
        assert!(output_sample_capacity(4800, 48_000, 16_000, 0) >= 1600);
        assert!(output_sample_capacity(800, 8_000, 16_000, 0) >= 1600);
    }

    #[test]
    fn sample_format_parser_rejects_invalid_values() {
        assert_eq!(
            sample_format_from_i32(ffi::AVSampleFormat::AV_SAMPLE_FMT_FLT as i32).unwrap(),
            ffi::AVSampleFormat::AV_SAMPLE_FMT_FLT
        );
        assert!(sample_format_from_i32(ffi::AVSampleFormat::AV_SAMPLE_FMT_NONE as i32).is_err());
    }

    #[test]
    fn audio_duration_uses_sample_rate() {
        let audio = AudioBuffer {
            samples: vec![0.0; WHISPER_SAMPLE_RATE as usize * 2],
            sample_rate: WHISPER_SAMPLE_RATE,
        };
        assert!((audio.duration_seconds() - 2.0).abs() < f32::EPSILON);
    }
}

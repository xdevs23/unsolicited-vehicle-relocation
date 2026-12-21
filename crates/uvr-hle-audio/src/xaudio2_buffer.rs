// SPDX-License-Identifier: MIT

use std::collections::VecDeque;

use crate::xaudio2_abi::{XAUDIO2_END_OF_STREAM, XAUDIO2_LOOP_INFINITE, XAudio2Buffer};

#[derive(Debug, Clone)]
pub(crate) struct QueuedAudioBuffer {
    samples: Vec<f32>,
    channels: usize,
    play_begin: usize,
    play_end: usize,
    loop_begin: usize,
    loop_end: usize,
    pub(crate) loops_remaining: u32,
    cursor: usize,
    pub(crate) context: u64,
    pub(crate) end_of_stream: bool,
}

impl QueuedAudioBuffer {
    pub(crate) fn from_decoded(xbuf: XAudio2Buffer, samples: Vec<f32>, channels: u16) -> Self {
        let ch = usize::from(channels).max(1);
        let total_frames = samples.len() / ch;
        let play_begin = usize::try_from(xbuf.play_begin)
            .unwrap_or(total_frames)
            .min(total_frames);
        let play_end = if xbuf.play_length > 0 {
            play_begin
                .saturating_add(usize::try_from(xbuf.play_length).unwrap_or(0))
                .min(total_frames)
        } else {
            total_frames
        };
        let (loop_begin, loop_end, loops_remaining) =
            if xbuf.loop_count > 0 && play_begin < play_end {
                let lb = usize::try_from(xbuf.loop_begin)
                    .unwrap_or(play_begin)
                    .clamp(play_begin, play_end);
                let le = if xbuf.loop_length > 0 {
                    lb.saturating_add(usize::try_from(xbuf.loop_length).unwrap_or(0))
                        .min(play_end)
                } else {
                    play_end
                };
                if lb < le {
                    (lb, le, xbuf.loop_count)
                } else {
                    (play_begin, play_end, 0)
                }
            } else {
                (play_begin, play_end, 0)
            };
        Self {
            samples,
            channels: ch,
            play_begin,
            play_end,
            loop_begin,
            loop_end,
            loops_remaining,
            cursor: play_begin,
            context: xbuf.context,
            end_of_stream: (xbuf.flags & XAUDIO2_END_OF_STREAM) != 0,
        }
    }

    pub(crate) const fn is_finished(&self) -> bool {
        self.cursor >= self.play_end
    }

    fn frame(&self, frame_idx: usize) -> Option<&[f32]> {
        let start = frame_idx.checked_mul(self.channels)?;
        let end = start.checked_add(self.channels)?;
        self.samples.get(start..end)
    }

    pub(crate) fn current_frame(&self) -> Option<&[f32]> {
        if self.is_finished() {
            return None;
        }
        self.frame(self.cursor)
    }

    pub(crate) fn first_playable_frame(&self) -> Option<&[f32]> {
        if self.play_begin >= self.play_end {
            return None;
        }
        self.frame(self.play_begin)
    }

    pub(crate) fn peek_next_frame(&self) -> Option<&[f32]> {
        let next = self.cursor.saturating_add(1);
        if self.loops_remaining > 0 && next >= self.loop_end {
            return self.frame(self.loop_begin);
        }
        if next < self.play_end {
            return self.frame(next);
        }
        None
    }

    pub(crate) fn advance_one_frame(&mut self) -> bool {
        self.cursor = self.cursor.saturating_add(1);
        if self.loops_remaining > 0 && self.cursor >= self.loop_end {
            if self.loops_remaining != XAUDIO2_LOOP_INFINITE {
                self.loops_remaining -= 1;
            }
            self.cursor = self.loop_begin;
            return false;
        }
        self.cursor >= self.play_end
    }
}

pub(crate) fn drop_finished_front(queue: &mut VecDeque<QueuedAudioBuffer>) {
    while queue.front().is_some_and(QueuedAudioBuffer::is_finished) {
        drop(queue.pop_front());
    }
}

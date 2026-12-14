// SPDX-License-Identifier: MIT
#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
compile_error!("controller bridge requires x86_64 Linux");

use std::io;
use std::mem::{offset_of, size_of};
use std::os::fd::RawFd;

use controller_core::sys::{
    ioctl_ptr, ioctl_ptr_len, linux_ior, linux_iowr, read_fd, truncate_utf8, write_fd,
};

include!(concat!(env!("OUT_DIR"), "/supported_products.rs"));

pub const HID_MAX_DESCRIPTOR_SIZE: usize = 4096;
pub const UHID_DATA_MAX: usize = 4096;
pub const UHID_NAME_MAX: usize = 128;
pub const UHID_PHYS_MAX: usize = 64;
pub const UHID_UNIQ_MAX: usize = 64;

pub const HIDIOCGRDESCSIZE: u64 = linux_ior(b'H', 0x01, 4);
pub const HIDIOCGRDESC: u64 = linux_ior(b'H', 0x02, 4100);
pub const HIDIOCGRAWINFO: u64 = linux_ior(b'H', 0x03, 8);

const _: () = assert!(HIDIOCGRDESCSIZE == 0x8004_4801);
const _: () = assert!(HIDIOCGRDESC == 0x9004_4802);
const _: () = assert!(HIDIOCGRAWINFO == 0x8008_4803);

#[must_use]
pub const fn hidiocgrawname(len: u32) -> u64 {
    linux_ior(b'H', 0x04, len)
}

#[must_use]
pub const fn hidiocgrawphys(len: u32) -> u64 {
    linux_ior(b'H', 0x05, len)
}

#[must_use]
pub const fn hidiocgfeature(len: u32) -> u64 {
    linux_iowr(b'H', 0x07, len)
}

#[must_use]
pub const fn hidiocgrawuniq(len: u32) -> u64 {
    linux_ior(b'H', 0x08, len)
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct HidrawReportDescriptor {
    pub size: u32,
    pub value: [u8; HID_MAX_DESCRIPTOR_SIZE],
}

const _: () = assert!(size_of::<HidrawReportDescriptor>() == 4100);

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct HidrawDevInfo {
    pub bustype: u32,
    pub vendor: i16,
    pub product: i16,
}

const _: () = assert!(size_of::<HidrawDevInfo>() == 8);

pub const UHID_DESTROY: u32 = 1;
pub const UHID_OUTPUT: u32 = 6;
pub const UHID_GET_REPORT: u32 = 9;
pub const UHID_GET_REPORT_REPLY: u32 = 10;
pub const UHID_CREATE2: u32 = 11;
pub const UHID_INPUT2: u32 = 12;
pub const UHID_SET_REPORT: u32 = 13;
pub const UHID_SET_REPORT_REPLY: u32 = 14;

pub const UHID_FEATURE_REPORT: u8 = 0;
pub const UHID_OUTPUT_REPORT: u8 = 1;

pub const UHID_EVENT_SIZE: usize = 4380;

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct UhidCreate2Req {
    pub name: [u8; UHID_NAME_MAX],
    pub phys: [u8; UHID_PHYS_MAX],
    pub uniq: [u8; UHID_UNIQ_MAX],
    pub rd_size: u16,
    pub bus: u16,
    pub vendor: u32,
    pub product: u32,
    pub version: u32,
    pub country: u32,
    pub rd_data: [u8; HID_MAX_DESCRIPTOR_SIZE],
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct UhidInput2Req {
    pub size: u16,
    pub data: [u8; UHID_DATA_MAX],
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct UhidOutputReq {
    pub data: [u8; UHID_DATA_MAX],
    pub size: u16,
    pub rtype: u8,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct UhidGetReportReq {
    pub id: u32,
    pub rnum: u8,
    pub rtype: u8,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct UhidGetReportReplyReq {
    pub id: u32,
    pub err: u16,
    pub size: u16,
    pub data: [u8; UHID_DATA_MAX],
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct UhidSetReportReq {
    pub id: u32,
    pub rnum: u8,
    pub rtype: u8,
    pub size: u16,
    pub data: [u8; UHID_DATA_MAX],
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct UhidSetReportReplyReq {
    pub id: u32,
    pub err: u16,
}

const _: () = assert!(size_of::<UhidCreate2Req>() == 4372);
const _: () = assert!(size_of::<UhidInput2Req>() == 4098);
const _: () = assert!(size_of::<UhidOutputReq>() == 4099);
const _: () = assert!(size_of::<UhidGetReportReq>() == 6);
const _: () = assert!(size_of::<UhidGetReportReplyReq>() == 4104);
const _: () = assert!(size_of::<UhidSetReportReq>() == 4104);
const _: () = assert!(size_of::<UhidSetReportReplyReq>() == 6);
const _: () = assert!(offset_of!(UhidCreate2Req, name) == 0);
const _: () = assert!(offset_of!(UhidCreate2Req, phys) == 128);
const _: () = assert!(offset_of!(UhidCreate2Req, uniq) == 192);
const _: () = assert!(offset_of!(UhidCreate2Req, rd_size) == 256);
const _: () = assert!(offset_of!(UhidCreate2Req, bus) == 258);
const _: () = assert!(offset_of!(UhidCreate2Req, vendor) == 260);
const _: () = assert!(offset_of!(UhidCreate2Req, product) == 264);
const _: () = assert!(offset_of!(UhidCreate2Req, version) == 268);
const _: () = assert!(offset_of!(UhidCreate2Req, country) == 272);
const _: () = assert!(offset_of!(UhidCreate2Req, rd_data) == 276);
const _: () = assert!(offset_of!(UhidInput2Req, size) == 0);
const _: () = assert!(offset_of!(UhidInput2Req, data) == 2);
const _: () = assert!(offset_of!(UhidOutputReq, data) == 0);
const _: () = assert!(offset_of!(UhidOutputReq, size) == 4096);
const _: () = assert!(offset_of!(UhidOutputReq, rtype) == 4098);
const _: () = assert!(offset_of!(UhidGetReportReq, id) == 0);
const _: () = assert!(offset_of!(UhidGetReportReq, rnum) == 4);
const _: () = assert!(offset_of!(UhidGetReportReq, rtype) == 5);
const _: () = assert!(offset_of!(UhidGetReportReplyReq, id) == 0);
const _: () = assert!(offset_of!(UhidGetReportReplyReq, err) == 4);
const _: () = assert!(offset_of!(UhidGetReportReplyReq, size) == 6);
const _: () = assert!(offset_of!(UhidGetReportReplyReq, data) == 8);
const _: () = assert!(offset_of!(UhidSetReportReq, id) == 0);
const _: () = assert!(offset_of!(UhidSetReportReq, rnum) == 4);
const _: () = assert!(offset_of!(UhidSetReportReq, rtype) == 5);
const _: () = assert!(offset_of!(UhidSetReportReq, size) == 6);
const _: () = assert!(offset_of!(UhidSetReportReq, data) == 8);
const _: () = assert!(offset_of!(UhidSetReportReplyReq, id) == 0);
const _: () = assert!(offset_of!(UhidSetReportReplyReq, err) == 4);

#[repr(C)]
#[derive(Clone, Copy)]
pub struct UhidEvent {
    raw: [u8; UHID_EVENT_SIZE],
}

const _: () = assert!(size_of::<UhidEvent>() == UHID_EVENT_SIZE);

impl UhidEvent {
    #[must_use]
    fn with_type(event_type: u32) -> Self {
        let mut raw = [0u8; UHID_EVENT_SIZE];
        raw[..4].copy_from_slice(&event_type.to_ne_bytes());
        Self { raw }
    }

    #[must_use]
    pub fn create2(req: &UhidCreate2Req) -> Self {
        let mut ev = Self::with_type(UHID_CREATE2);
        let body = &mut ev.raw[4..];
        let rd_size = req.rd_size;
        let bus = req.bus;
        let vendor = req.vendor;
        let product = req.product;
        let version = req.version;
        let country = req.country;
        body[0..128].copy_from_slice(&req.name);
        body[128..192].copy_from_slice(&req.phys);
        body[192..256].copy_from_slice(&req.uniq);
        body[256..258].copy_from_slice(&rd_size.to_ne_bytes());
        body[258..260].copy_from_slice(&bus.to_ne_bytes());
        body[260..264].copy_from_slice(&vendor.to_ne_bytes());
        body[264..268].copy_from_slice(&product.to_ne_bytes());
        body[268..272].copy_from_slice(&version.to_ne_bytes());
        body[272..276].copy_from_slice(&country.to_ne_bytes());
        body[276..276 + HID_MAX_DESCRIPTOR_SIZE].copy_from_slice(&req.rd_data);
        ev
    }

    #[must_use]
    pub fn input2(req: &UhidInput2Req) -> Self {
        let mut ev = Self::with_type(UHID_INPUT2);
        let body = &mut ev.raw[4..];
        let size = req.size;
        body[0..2].copy_from_slice(&size.to_ne_bytes());
        body[2..2 + UHID_DATA_MAX].copy_from_slice(&req.data);
        ev
    }

    #[must_use]
    pub fn get_report_reply(req: &UhidGetReportReplyReq) -> Self {
        let mut ev = Self::with_type(UHID_GET_REPORT_REPLY);
        let body = &mut ev.raw[4..];
        let id = req.id;
        let err = req.err;
        let size = req.size;
        body[0..4].copy_from_slice(&id.to_ne_bytes());
        body[4..6].copy_from_slice(&err.to_ne_bytes());
        body[6..8].copy_from_slice(&size.to_ne_bytes());
        body[8..8 + UHID_DATA_MAX].copy_from_slice(&req.data);
        ev
    }

    #[must_use]
    pub fn set_report_reply(req: UhidSetReportReplyReq) -> Self {
        let mut ev = Self::with_type(UHID_SET_REPORT_REPLY);
        let body = &mut ev.raw[4..];
        let id = req.id;
        let err = req.err;
        body[0..4].copy_from_slice(&id.to_ne_bytes());
        body[4..6].copy_from_slice(&err.to_ne_bytes());
        ev
    }

    #[must_use]
    pub fn destroy() -> Self {
        Self::with_type(UHID_DESTROY)
    }

    #[must_use]
    pub fn event_type(&self) -> u32 {
        u32::from_ne_bytes([self.raw[0], self.raw[1], self.raw[2], self.raw[3]])
    }

    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        &self.raw
    }

    #[must_use]
    pub fn as_output(&self) -> Option<UhidOutputReq> {
        if self.event_type() != UHID_OUTPUT {
            return None;
        }
        let body = &self.raw[4..];
        let mut data = [0u8; UHID_DATA_MAX];
        data.copy_from_slice(&body[0..UHID_DATA_MAX]);
        let size = u16::from_ne_bytes([body[4096], body[4097]]);
        let rtype = body[4098];
        Some(UhidOutputReq { data, size, rtype })
    }

    #[must_use]
    pub fn as_get_report(&self) -> Option<UhidGetReportReq> {
        if self.event_type() != UHID_GET_REPORT {
            return None;
        }
        let body = &self.raw[4..];
        let id = u32::from_ne_bytes([body[0], body[1], body[2], body[3]]);
        let rnum = body[4];
        let rtype = body[5];
        Some(UhidGetReportReq { id, rnum, rtype })
    }

    #[must_use]
    pub fn as_set_report(&self) -> Option<UhidSetReportReq> {
        if self.event_type() != UHID_SET_REPORT {
            return None;
        }
        let body = &self.raw[4..];
        let id = u32::from_ne_bytes([body[0], body[1], body[2], body[3]]);
        let rnum = body[4];
        let rtype = body[5];
        let size = u16::from_ne_bytes([body[6], body[7]]);
        let mut data = [0u8; UHID_DATA_MAX];
        data.copy_from_slice(&body[8..8 + UHID_DATA_MAX]);
        Some(UhidSetReportReq {
            id,
            rnum,
            rtype,
            size,
            data,
        })
    }
}

#[must_use]
pub fn is_supported_device(bustype: u16, vendor: u16, product: u16) -> bool {
    SUPPORTED_BUS_IDS.contains(&bustype)
        && vendor == VENDOR_ID
        && SUPPORTED_PRODUCT_IDS.contains(&product)
}

pub fn copy_cstr_field<const N: usize>(dest: &mut [u8; N], text: &str) {
    let limit = N.saturating_sub(1);
    let truncated = truncate_utf8(text, limit);
    let bytes = truncated.as_bytes();
    dest.fill(0);
    dest[..bytes.len()].copy_from_slice(bytes);
}

fn decode_cstr(raw: &[u8], max_bytes: usize) -> String {
    let end = raw.iter().position(|&b| b == 0).unwrap_or(raw.len());
    let text = String::from_utf8_lossy(&raw[..end]);
    truncate_utf8(&text, max_bytes)
}

pub fn query_devinfo(fd: RawFd) -> io::Result<(u16, u16, u16)> {
    let mut info = HidrawDevInfo {
        bustype: 0,
        vendor: 0,
        product: 0,
    };
    // SAFETY: info is valid writable repr(C) HidrawDevInfo storage matching HIDIOCGRAWINFO (8 bytes).
    unsafe { ioctl_ptr(fd, HIDIOCGRAWINFO, (&raw mut info).cast::<u8>()) }?;
    let Ok(bustype) = u16::try_from(info.bustype) else {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "hidraw bustype out of u16 range",
        ));
    };
    let vendor = u16::from_ne_bytes(info.vendor.to_ne_bytes());
    let product = u16::from_ne_bytes(info.product.to_ne_bytes());
    Ok((bustype, vendor, product))
}

pub fn query_report_descriptor(fd: RawFd) -> io::Result<Vec<u8>> {
    let mut desc_size: i32 = 0;
    // SAFETY: desc_size is valid writable i32 storage matching HIDIOCGRDESCSIZE (4 bytes).
    unsafe { ioctl_ptr(fd, HIDIOCGRDESCSIZE, (&raw mut desc_size).cast::<u8>()) }?;
    let Ok(size_usize) = usize::try_from(desc_size) else {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "negative report descriptor size",
        ));
    };
    if size_usize == 0 || size_usize > HID_MAX_DESCRIPTOR_SIZE {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "report descriptor size out of range",
        ));
    }
    let mut desc = HidrawReportDescriptor {
        size: u32::try_from(size_usize)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "descriptor size overflow"))?,
        value: [0u8; HID_MAX_DESCRIPTOR_SIZE],
    };
    // SAFETY: desc is valid writable repr(C) HidrawReportDescriptor storage matching HIDIOCGRDESC (4100 bytes).
    unsafe { ioctl_ptr(fd, HIDIOCGRDESC, (&raw mut desc).cast::<u8>()) }?;
    let actual = usize::try_from(desc.size)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "invalid descriptor size"))?
        .min(HID_MAX_DESCRIPTOR_SIZE);
    if actual == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "empty report descriptor",
        ));
    }
    Ok(desc.value[..actual].to_vec())
}

pub fn query_raw_name(fd: RawFd) -> io::Result<String> {
    let mut buf = [0u8; UHID_NAME_MAX];
    let len = u32::try_from(buf.len())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "invalid name buffer length"))?;
    // SAFETY: buf is valid writable memory of exact length len encoded into hidiocgrawname(len).
    unsafe { ioctl_ptr(fd, hidiocgrawname(len), buf.as_mut_ptr()) }?;
    Ok(decode_cstr(&buf, UHID_NAME_MAX - 1))
}

pub fn query_raw_phys(fd: RawFd) -> io::Result<String> {
    let mut buf = [0u8; UHID_PHYS_MAX];
    let len = u32::try_from(buf.len())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "invalid phys buffer length"))?;
    // SAFETY: buf is valid writable memory of exact length len encoded into hidiocgrawphys(len).
    unsafe { ioctl_ptr(fd, hidiocgrawphys(len), buf.as_mut_ptr()) }?;
    Ok(decode_cstr(&buf, UHID_PHYS_MAX - 1))
}

pub fn query_raw_uniq(fd: RawFd) -> io::Result<String> {
    let mut buf = [0u8; UHID_UNIQ_MAX];
    let len = u32::try_from(buf.len())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "invalid uniq buffer length"))?;
    // SAFETY: buf is valid writable memory of exact length len encoded into hidiocgrawuniq(len).
    unsafe { ioctl_ptr(fd, hidiocgrawuniq(len), buf.as_mut_ptr()) }?;
    Ok(decode_cstr(&buf, UHID_UNIQ_MAX - 1))
}

pub fn get_feature_report(fd: RawFd, rnum: u8, expected_len: usize) -> io::Result<Vec<u8>> {
    let clamped = expected_len.clamp(1, UHID_DATA_MAX);
    let mut buf = vec![0u8; clamped];
    buf[0] = rnum;
    let len_u32 = u32::try_from(buf.len())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "feature length overflow"))?;
    // SAFETY: buf is valid writable memory of exact length len_u32 encoded into hidiocgfeature(len_u32).
    let n = unsafe { ioctl_ptr_len(fd, hidiocgfeature(len_u32), buf.as_mut_ptr()) }?.min(buf.len());
    buf.truncate(n);
    Ok(buf)
}

pub fn write_uhid_event(fd: RawFd, event: &UhidEvent) -> io::Result<()> {
    let bytes = event.as_bytes();
    let written = write_fd(fd, bytes)?;
    if written != bytes.len() {
        return Err(io::Error::new(
            io::ErrorKind::WriteZero,
            "short write to uhid device",
        ));
    }
    Ok(())
}

pub fn read_uhid_event(fd: RawFd) -> io::Result<Option<UhidEvent>> {
    let mut raw = [0u8; UHID_EVENT_SIZE];
    match read_fd(fd, &mut raw) {
        Ok(0) => Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            "uhid device returned EOF",
        )),
        Ok(n) if n < 4 => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "truncated uhid event header",
        )),
        Ok(_) => Ok(Some(UhidEvent { raw })),
        Err(err) if err.kind() == io::ErrorKind::WouldBlock => Ok(None),
        Err(err) => Err(err),
    }
}

#[cfg(test)]
mod layout_tests {
    use std::mem::{offset_of, size_of};

    use super::{
        UHID_EVENT_SIZE, UhidCreate2Req, UhidGetReportReplyReq, UhidGetReportReq, UhidInput2Req,
        UhidOutputReq, UhidSetReportReplyReq, UhidSetReportReq,
    };

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct UhidStartReq {
        _dev_flags: u64,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    union UhidEventUnionLayout {
        _create2: UhidCreate2Req,
        _start: UhidStartReq,
        _input2: UhidInput2Req,
        _output: UhidOutputReq,
        _get_report: UhidGetReportReq,
        _get_report_reply: UhidGetReportReplyReq,
        _set_report: UhidSetReportReq,
        _set_report_reply: UhidSetReportReplyReq,
    }

    #[repr(C, packed)]
    #[derive(Clone, Copy)]
    struct UhidEventLayout {
        _event_type: u32,
        u: UhidEventUnionLayout,
    }

    #[test]
    fn uhid_event_layout_matches_linux_uapi() {
        assert_eq!(size_of::<UhidEventUnionLayout>(), 4376);
        assert_eq!(size_of::<UhidEventLayout>(), UHID_EVENT_SIZE);
        assert_eq!(offset_of!(UhidEventLayout, u), 4);
    }
}

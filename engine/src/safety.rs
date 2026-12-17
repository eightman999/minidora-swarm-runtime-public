//! Safety boundaries: SSRF/private-IP blocking, Imozuru wall/login detection,
//! pure-Rust SHA-256, safe identifier validation, and atomic file persistence.

use std::fs::{self, File};
use std::io::{self, Write};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, ToSocketAddrs};
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

/// Validate a safe topic or file stem (ASCII lowercase/digits/hyphen/underscore, no traversal).
pub fn validate_slug(name: &str, label: &str) -> Result<String, String> {
    let trimmed = name.trim();
    if trimmed.is_empty() || trimmed.len() > 80 {
        return Err(format!("{label} must be 1..=80 characters"));
    }
    if trimmed.starts_with('.') || trimmed.contains("..") || trimmed.contains('/') || trimmed.contains('\\') {
        return Err(format!("{label} contains disallowed path characters"));
    }
    if !trimmed
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
    {
        return Err(format!(
            "{label} must contain only ASCII alphanumeric, '-', or '_' characters"
        ));
    }
    Ok(trimmed.to_owned())
}

/// Validate a relative filename inside `sources/` (e.g. `author-2026-note.md` or `paper.txt`).
pub fn validate_source_filename(name: &str) -> Result<String, String> {
    let trimmed = name.trim();
    if trimmed.is_empty() || trimmed.len() > 120 {
        return Err("source filename must be 1..=120 characters".to_owned());
    }
    if trimmed.starts_with('.')
        || trimmed.contains("..")
        || trimmed.contains('/')
        || trimmed.contains('\\')
    {
        return Err("source filename must not contain path separators or '..'".to_owned());
    }
    if !trimmed
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
    {
        return Err("source filename contains disallowed characters".to_owned());
    }
    Ok(trimmed.to_owned())
}

/// Strict SSRF guard: only `http://` or `https://` to public, non-private IPs.
pub fn validate_public_http_url(url: &str) -> Result<String, String> {
    let trimmed = url.trim();
    let rest = if let Some(r) = trimmed.strip_prefix("https://") {
        r
    } else if let Some(r) = trimmed.strip_prefix("http://") {
        r
    } else {
        return Err("only http:// and https:// URLs are allowed".to_owned());
    };
    if trimmed.chars().any(|c| c.is_control() || c.is_whitespace()) {
        return Err("URL must not contain whitespace or control characters".to_owned());
    }
    let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
    if authority.is_empty() || authority.contains('@') {
        return Err("URL authority is missing or contains credentials".to_owned());
    }
    let (host, port) = split_host_port(authority, trimmed.starts_with("https://"))?;
    let host_lower = host.to_ascii_lowercase();
    if host_lower == "localhost"
        || host_lower.ends_with(".localhost")
        || host_lower.ends_with(".local")
        || host_lower.ends_with(".internal")
        || host_lower == "metadata.google.internal"
    {
        return Err(format!("refused private/local host: {host}"));
    }
    // Check literal IP first (works even offline in unit tests).
    if let Ok(ip) = host.parse::<IpAddr>() {
        if is_non_public_ip(ip) {
            return Err(format!("refused non-public IP address: {ip}"));
        }
        return Ok(trimmed.to_owned());
    }
    // Resolve DNS and check every returned address.
    let addrs = (host.as_str(), port)
        .to_socket_addrs()
        .map_err(|e| format!("DNS resolution failed for {host}: {e}"))?;
    let mut saw_any = false;
    for sock in addrs {
        saw_any = true;
        if is_non_public_ip(sock.ip()) {
            return Err(format!(
                "refused URL resolving to non-public IP: {} ({})",
                host,
                sock.ip()
            ));
        }
    }
    if !saw_any {
        return Err(format!("DNS returned no addresses for {host}"));
    }
    Ok(trimmed.to_owned())
}

fn split_host_port(authority: &str, https: bool) -> Result<(String, u16), String> {
    let default_port = if https { 443 } else { 80 };
    if let Some(rest) = authority.strip_prefix('[') {
        let (ip, tail) = rest
            .split_once(']')
            .ok_or_else(|| "unclosed IPv6 bracket in URL".to_owned())?;
        let port = if let Some(p) = tail.strip_prefix(':') {
            p.parse::<u16>().map_err(|_| "invalid port".to_owned())?
        } else if tail.is_empty() {
            default_port
        } else {
            return Err("invalid authority after IPv6 address".to_owned());
        };
        return Ok((ip.to_owned(), port));
    }
    if let Some((h, p)) = authority.rsplit_once(':') {
        if !h.is_empty() && p.bytes().all(|b| b.is_ascii_digit()) {
            let port = p.parse::<u16>().map_err(|_| "invalid port".to_owned())?;
            return Ok((h.to_owned(), port));
        }
    }
    Ok((authority.to_owned(), default_port))
}

pub fn is_non_public_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => is_non_public_v4(v4),
        IpAddr::V6(v6) => is_non_public_v6(v6),
    }
}

fn is_non_public_v4(ip: Ipv4Addr) -> bool {
    let o = ip.octets();
    ip.is_private()
        || ip.is_loopback()
        || ip.is_link_local()
        || ip.is_broadcast()
        || ip.is_documentation()
        || ip.is_unspecified()
        || ip.is_multicast()
        || (o[0] == 100 && (64..=127).contains(&o[1])) // CGNAT 100.64.0.0/10
        || (o[0] == 198 && (18..=19).contains(&o[1])) // RFC 2544 benchmarking 198.18.0.0/15
        || o[0] == 0
        || o[0] >= 240
}

fn is_non_public_v6(ip: Ipv6Addr) -> bool {
    if let Some(v4) = ip.to_ipv4() {
        return is_non_public_v4(v4);
    }
    let seg0 = ip.segments()[0];
    ip.is_loopback()
        || ip.is_unspecified()
        || ip.is_multicast()
        || (seg0 & 0xfe00) == 0xfc00 // fc00::/7 ULA
        || (seg0 & 0xffc0) == 0xfe80 // fe80::/10 link-local
}

/// Detect bot-challenge, CAPTCHA, Cloudflare interstitial, or login wall pages.
/// Returns `Some(reason)` if the content appears gated/blocked and MUST NOT be ingested.
pub fn detect_wall_or_challenge(title: &str, text: &str) -> Option<&'static str> {
    let sample_head: String = format!(
        "{}\n{}",
        title.to_ascii_lowercase(),
        text.chars().take(2500).collect::<String>().to_ascii_lowercase()
    );
    let compact_chars = text.chars().filter(|c| !c.is_whitespace()).count();

    let hard_markers = [
        ("just a moment...", "cloudflare_challenge"),
        ("attention required! | cloudflare", "cloudflare_challenge"),
        ("verify you are human", "bot_challenge"),
        ("checking your browser before accessing", "bot_challenge"),
        ("enable javascript and cookies to continue", "bot_challenge"),
        ("cf-challenge", "cloudflare_challenge"),
        ("captcha", "captcha_wall"),
        ("recaptcha", "captcha_wall"),
        ("hcaptcha", "captcha_wall"),
        ("turnstile", "captcha_wall"),
        ("access denied", "access_denied"),
        ("please log in to continue", "login_wall"),
        ("sign in to continue", "login_wall"),
        ("subscribe to read", "paywall"),
        ("人間であることを確認", "bot_challenge"),
        ("ログインしてください", "login_wall"),
        ("会員限定記事", "paywall"),
    ];
    for (needle, reason) in hard_markers {
        // Long legitimate articles may mention "captcha" in prose; only trigger on short pages
        // or when the marker appears in the title.
        let in_title = title.to_ascii_lowercase().contains(needle);
        if in_title || (compact_chars < 2200 && sample_head.contains(needle)) {
            return Some(reason);
        }
    }
    None
}

/// Atomic file write (`tmp -> sync_all -> rename`) inside the target directory.
pub fn write_atomic(path: &Path, bytes: &[u8]) -> io::Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let pid = std::process::id();
    let file_name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("tmp");
    let tmp = path.with_file_name(format!(".{file_name}.tmp.{pid}.{nanos}"));
    {
        let mut f = File::create(&tmp)?;
        f.write_all(bytes)?;
        f.sync_all()?;
    }
    fs::rename(&tmp, path)?;
    Ok(())
}

/// Current UTC timestamp as ISO-8601 (`YYYY-MM-DDTHH:MM:SSZ`) and Unix days since 1970-01-01.
pub fn utc_now() -> (String, u32) {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let h = rem / 3600;
    let m = (rem % 3600) / 60;
    let s = rem % 60;
    let (y, mo, d) = civil_from_days(days);
    (
        format!("{y:04}-{mo:02}-{d:02}T{h:02}:{m:02}:{s:02}Z"),
        days.max(0) as u32,
    )
}

fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    (y, m as u32, d as u32)
}

/// Pure-Rust FIPS 180-4 SHA-256 hex digest (zero external dependencies).
pub fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];

    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut padded = Vec::with_capacity(((data.len() + 9 + 63) / 64) * 64);
    padded.extend_from_slice(data);
    padded.push(0x80);
    while padded.len() % 64 != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in padded.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[4 * i],
                chunk[4 * i + 1],
                chunk[4 * i + 2],
                chunk[4 * i + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    let mut hex = String::with_capacity(64);
    for word in h {
        use std::fmt::Write as _;
        let _ = write!(hex, "{word:08x}");
    }
    hex
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_known_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn ssrf_blocks_private_and_local_urls() {
        assert!(validate_public_http_url("http://127.0.0.1:8080/x").is_err());
        assert!(validate_public_http_url("http://192.168.1.1/").is_err());
        assert!(validate_public_http_url("http://169.254.169.254/latest").is_err());
        assert!(validate_public_http_url("http://[::1]/").is_err());
        assert!(validate_public_http_url("http://[::127.0.0.1]/").is_err());
        assert!(validate_public_http_url("http://198.18.0.1/").is_err());
        assert!(validate_public_http_url("http://localhost/admin").is_err());
        assert!(validate_public_http_url("file:///etc/passwd").is_err());
        assert!(validate_public_http_url("https://1.1.1.1/").is_ok());
    }

    #[test]
    fn wall_detection_catches_cloudflare_but_not_long_article() {
        assert_eq!(
            detect_wall_or_challenge("Just a moment...", "Checking your browser"),
            Some("cloudflare_challenge")
        );
        let long_article = "This paper studies CAPTCHA usability. ".repeat(120);
        assert_eq!(
            detect_wall_or_challenge("Usability Study", &long_article),
            None
        );
    }
}

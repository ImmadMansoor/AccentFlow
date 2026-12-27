use std::collections::HashMap;

/// Pure-Rust deterministic Text Normalizer (TN) between Transcript Review and Kyutai Pocket TTS.
/// Prevents SentencePiece CALM mispronunciations on numbers, currencies, years, decimals,
/// percentages, smart punctuation, and common tech/Indian-English acronyms (zero GPL espeak-ng!).
pub fn normalize_for_tts(input: &str, glossary_overrides: &[(String, String)]) -> String {
    let mut text = sanitize_punctuation(input);

    // 1. Apply user-defined glossary overrides first in a single longest-match-first pass
    // (prevents cascading replacements and handles symbols like C++, C#, .NET cleanly).
    text = apply_glossary_single_pass(&text, glossary_overrides);

    // 2. Normalize token-by-token (currencies, percentages, decimals, years, integers, acronyms)
    let acronyms = default_acronyms();
    let mut out_tokens = Vec::new();

    for raw_tok in text.split_whitespace() {
        let (lead, core, trail) = split_affixes(raw_tok);
        if core.is_empty() {
            out_tokens.push(raw_tok.to_string());
            continue;
        }

        let expanded = if let Some(curr) = expand_currency(core) {
            curr
        } else if let Some(pct) = expand_percent(core) {
            pct
        } else if let Some(ord) = expand_ordinal(core) {
            ord
        } else if let Some(dec) = expand_decimal(core) {
            dec
        } else if let Some(num) = expand_integer_or_year(core) {
            num
        } else if let Some(acro) = acronyms.get(core) {
            (*acro).to_string()
        } else {
            core.to_string()
        };

        out_tokens.push(format!("{lead}{expanded}{trail}"));
    }

    let joined = out_tokens.join(" ");
    // Ensure clean capitalization & terminal punctuation for Pocket TTS EOS stability
    let trimmed = joined.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let mut chars = trimmed.chars();
    let first = chars.next().unwrap();
    let mut final_str = String::with_capacity(trimmed.len() + 2);
    for c in first.to_uppercase() {
        final_str.push(c);
    }
    final_str.push_str(chars.as_str());
    if final_str
        .chars()
        .last()
        .map(|c| c.is_alphanumeric())
        .unwrap_or(false)
    {
        final_str.push('.');
    }
    final_str
}

fn sanitize_punctuation(s: &str) -> String {
    s.replace(['\u{2018}', '\u{2019}'], "'")
        .replace(['\u{201C}', '\u{201D}'], "\"")
        .replace(['\u{2013}', '\u{2014}'], " - ")
        .replace('\u{2026}', "...")
        .replace(';', ",")
        .replace(['\n', '\r', '\t'], " ")
}

fn apply_glossary_single_pass(text: &str, glossary_overrides: &[(String, String)]) -> String {
    let mut entries: Vec<(Vec<char>, &str)> = glossary_overrides
        .iter()
        .filter_map(|(from, to)| {
            let f = from.trim();
            let t = to.trim();
            if f.is_empty() || t.is_empty() {
                None
            } else {
                Some((f.to_lowercase().chars().collect::<Vec<char>>(), t))
            }
        })
        .collect();

    if entries.is_empty() {
        return text.to_string();
    }

    // Longest match first so e.g. "C++" wins over "C" and overlapping keys are deterministic.
    entries.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

    let chars: Vec<char> = text.chars().collect();
    let lower_chars: Vec<char> = chars
        .iter()
        .map(|c| c.to_lowercase().next().unwrap_or(*c))
        .collect();
    let mut out = String::with_capacity(text.len());

    let mut i = 0;
    while i < chars.len() {
        let mut matched = false;
        for (needle, replacement) in &entries {
            let n_len = needle.len();
            if i + n_len > chars.len() {
                continue;
            }
            let prev_ok = i == 0 || !chars[i - 1].is_alphanumeric();
            let next_ok = i + n_len == chars.len() || !chars[i + n_len].is_alphanumeric();
            if prev_ok && next_ok && lower_chars[i..i + n_len] == needle[..] {
                out.push_str(replacement);
                i += n_len;
                matched = true;
                break;
            }
        }
        if !matched {
            out.push(chars[i]);
            i += 1;
        }
    }
    out
}

fn split_affixes(tok: &str) -> (&str, &str, &str) {
    let lead_end = tok
        .find(|c: char| c.is_alphanumeric() || matches!(c, '$' | '£' | '€' | '₹'))
        .unwrap_or(tok.len());
    let rest = &tok[lead_end..];
    let trail_start = rest
        .rfind(|c: char| c.is_alphanumeric() || c == '%')
        .map(|i| i + rest[i..].chars().next().map(|c| c.len_utf8()).unwrap_or(1))
        .unwrap_or(0);
    (&tok[..lead_end], &rest[..trail_start], &rest[trail_start..])
}

fn default_acronyms() -> HashMap<&'static str, &'static str> {
    HashMap::from([
        ("UPI", "U P I"),
        ("API", "A P I"),
        ("APIs", "A P eyes"),
        ("SQL", "S Q L"),
        ("CLI", "C L I"),
        ("CPU", "C P U"),
        ("GPU", "G P U"),
        ("VRAM", "V RAM"),
        ("SDK", "S D K"),
        ("URL", "U R L"),
        ("HTML", "H T M L"),
        ("HTTP", "H T T P"),
        ("HTTPS", "H T T P S"),
        ("SSH", "S S H"),
        ("K8s", "Kubernetes"),
        ("k8s", "Kubernetes"),
        ("WAV", "wave"),
        ("FLAC", "flack"),
        ("MP4", "M P four"),
        ("MP3", "M P three"),
        ("MKV", "M K V"),
        ("ONNX", "onyx"),
        ("AI", "A I"),
        ("ML", "M L"),
        ("UI", "U I"),
        ("UX", "U X"),
        ("OS", "O S"),
        ("GitHub", "Git Hub"),
    ])
}

fn expand_currency(core: &str) -> Option<String> {
    let (major_sing, major_plur, minor_sing, minor_plur, rest) =
        if let Some(r) = core.strip_prefix('$') {
            ("dollar", "dollars", "cent", "cents", r)
        } else if let Some(r) = core.strip_prefix('£') {
            ("pound", "pounds", "penny", "pence", r)
        } else if let Some(r) = core.strip_prefix('€') {
            ("euro", "euros", "cent", "cents", r)
        } else if let Some(r) = core.strip_prefix('₹') {
            ("rupee", "rupees", "paisa", "paise", r)
        } else {
            return None;
        };

    let clean = rest.replace(',', "");
    if clean.is_empty() {
        return None;
    }

    if let Some((whole, frac)) = clean.split_once('.') {
        if whole.is_empty() || frac.is_empty() || !frac.chars().all(|c| c.is_ascii_digit()) {
            return None;
        }
        let w = whole.parse::<u64>().ok()?;
        let major = if w == 1 { major_sing } else { major_plur };
        if frac.len() > 2 {
            // Preserve >2 decimal precision (e.g. $1.125) without guessing minor units
            let digits = frac
                .chars()
                .map(digit_word)
                .collect::<Vec<_>>()
                .join(" ");
            return Some(format!("{} point {} {}", number_to_words(w), digits, major_plur));
        }
        // Right-pad a single fractional digit so "$1.5" == "$1.50" (50 cents, never 5 cents)
        let f_val = if frac.len() == 1 {
            frac.parse::<u64>().ok()? * 10
        } else {
            frac.parse::<u64>().ok()?
        };
        if f_val == 0 {
            return Some(format!("{} {}", number_to_words(w), major));
        }
        let minor = if f_val == 1 { minor_sing } else { minor_plur };
        return Some(format!(
            "{} {} and {} {}",
            number_to_words(w),
            major,
            number_to_words(f_val),
            minor
        ));
    }

    let n = clean.parse::<u64>().ok()?;
    let major = if n == 1 { major_sing } else { major_plur };
    Some(format!("{} {}", number_to_words(n), major))
}

fn expand_percent(core: &str) -> Option<String> {
    let rest = core.strip_suffix('%')?;
    let clean = rest.replace(',', "");
    if let Some(dec) = expand_decimal(&clean) {
        return Some(format!("{dec} percent"));
    }
    let n = clean.parse::<u64>().ok()?;
    Some(format!("{} percent", number_to_words(n)))
}

fn expand_ordinal(core: &str) -> Option<String> {
    let lower = core.to_lowercase();
    let num_str = lower
        .strip_suffix("st")
        .or_else(|| lower.strip_suffix("nd"))
        .or_else(|| lower.strip_suffix("rd"))
        .or_else(|| lower.strip_suffix("th"))?;
    let n = num_str.parse::<u64>().ok()?;
    if n == 0 || n > 999 {
        return None;
    }
    let exact = match n {
        1 => "first",
        2 => "second",
        3 => "third",
        4 => "fourth",
        5 => "fifth",
        6 => "sixth",
        7 => "seventh",
        8 => "eighth",
        9 => "ninth",
        10 => "tenth",
        11 => "eleventh",
        12 => "twelfth",
        20 => "twentieth",
        30 => "thirtieth",
        _ => "",
    };
    if !exact.is_empty() {
        return Some(exact.to_string());
    }
    Some(format!("{}th", number_to_words(n)))
}

fn expand_decimal(core: &str) -> Option<String> {
    let (whole, frac) = core.split_once('.')?;
    if whole.is_empty() || frac.is_empty() || !frac.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    let w = whole.replace(',', "").parse::<u64>().ok()?;
    let digits = frac
        .chars()
        .map(|c| digit_word(c))
        .collect::<Vec<_>>()
        .join(" ");
    Some(format!("{} point {}", number_to_words(w), digits))
}

fn expand_integer_or_year(core: &str) -> Option<String> {
    let clean = core.replace(',', "");
    if clean.is_empty() || !clean.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    // Leading-zero identifiers/codes (e.g. "0042", "007") must be spoken digit-by-digit
    if !core.contains(',') && clean.len() > 1 && clean.starts_with('0') {
        let digits = clean
            .chars()
            .map(digit_word)
            .collect::<Vec<_>>()
            .join(" ");
        return Some(digits);
    }
    let n = clean.parse::<u64>().ok()?;
    // Natural spoken years (1900–2099) without commas
    if !core.contains(',') && (1900..=2099).contains(&n) {
        let hi = n / 100;
        let lo = n % 100;
        if n == 2000 {
            return Some("two thousand".to_string());
        } else if hi == 20 && lo < 10 {
            return Some(format!("two thousand {}", number_to_words(lo)));
        } else if lo == 0 {
            return Some(format!("{} hundred", number_to_words(hi)));
        } else if lo < 10 {
            return Some(format!("{} oh {}", number_to_words(hi), number_to_words(lo)));
        } else {
            return Some(format!("{} {}", number_to_words(hi), number_to_words(lo)));
        }
    }
    if n <= 999_999_999 {
        Some(number_to_words(n))
    } else {
        None
    }
}

fn digit_word(c: char) -> &'static str {
    match c {
        '0' => "zero",
        '1' => "one",
        '2' => "two",
        '3' => "three",
        '4' => "four",
        '5' => "five",
        '6' => "six",
        '7' => "seven",
        '8' => "eight",
        '9' => "nine",
        _ => "",
    }
}

pub fn number_to_words(n: u64) -> String {
    const ONES: [&str; 20] = [
        "zero",
        "one",
        "two",
        "three",
        "four",
        "five",
        "six",
        "seven",
        "eight",
        "nine",
        "ten",
        "eleven",
        "twelve",
        "thirteen",
        "fourteen",
        "fifteen",
        "sixteen",
        "seventeen",
        "eighteen",
        "nineteen",
    ];
    const TENS: [&str; 10] = [
        "", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
    ];

    fn under_thousand(n: u64, parts: &mut Vec<String>) {
        if n >= 100 {
            parts.push(format!("{} hundred", ONES[(n / 100) as usize]));
        }
        let rem = n % 100;
        if rem >= 20 {
            let t = TENS[(rem / 10) as usize];
            let o = rem % 10;
            if o > 0 {
                parts.push(format!("{t} {}", ONES[o as usize]));
            } else {
                parts.push(t.to_string());
            }
        } else if rem > 0 {
            parts.push(ONES[rem as usize].to_string());
        }
    }

    if n == 0 {
        return "zero".to_string();
    }

    let mut parts = Vec::new();
    let millions = n / 1_000_000;
    let thousands = (n / 1_000) % 1_000;
    let rest = n % 1_000;

    if millions > 0 {
        let mut m = Vec::new();
        under_thousand(millions, &mut m);
        parts.push(format!("{} million", m.join(" ")));
    }
    if thousands > 0 {
        let mut t = Vec::new();
        under_thousand(thousands, &mut t);
        parts.push(format!("{} thousand", t.join(" ")));
    }
    if rest > 0 {
        under_thousand(rest, &mut parts);
    }

    parts.join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_currencies_years_decimals_and_acronyms() {
        let out = normalize_for_tts(
            "In 2026, UPI paid ₹500 and $1,250 at 98.5% on K8s.",
            &[],
        );
        assert!(out.contains("twenty twenty six"), "got: {out}");
        assert!(out.contains("U P I"), "got: {out}");
        assert!(out.contains("five hundred rupees"), "got: {out}");
        assert!(out.contains("one thousand two hundred fifty dollars"), "got: {out}");
        assert!(out.contains("ninety eight point five percent"), "got: {out}");
        assert!(out.contains("Kubernetes"), "got: {out}");
    }

    #[test]
    fn applies_user_glossary_overrides() {
        let glossary = vec![("lakh".to_string(), "hundred thousand".to_string())];
        let out = normalize_for_tts("we reached 2 lakh users", &glossary);
        assert_eq!(out, "We reached two hundred thousand users.");
    }

    #[test]
    fn currency_equivalence_minor_units_year_2000_and_leading_zeros() {
        assert_eq!(
            normalize_for_tts("Pay $1.5", &[]),
            normalize_for_tts("Pay $1.50", &[])
        );
        assert_eq!(
            normalize_for_tts("Pay $1.5", &[]),
            "Pay one dollar and fifty cents."
        );
        assert_eq!(
            normalize_for_tts("Pay $1.01", &[]),
            "Pay one dollar and one cent."
        );
        assert_eq!(
            normalize_for_tts("Pay ₹2.05", &[]),
            "Pay two rupees and five paise."
        );
        assert_eq!(
            normalize_for_tts("Pay ₹1.01", &[]),
            "Pay one rupee and one paisa."
        );
        assert_eq!(
            normalize_for_tts("Pay £3.20", &[]),
            "Pay three pounds and twenty pence."
        );
        assert_eq!(
            normalize_for_tts("Pay £1.01", &[]),
            "Pay one pound and one penny."
        );
        assert_eq!(
            normalize_for_tts("Rate $1.125", &[]),
            "Rate one point one two five dollars."
        );
        assert_eq!(
            normalize_for_tts("Code 0042", &[]),
            "Code zero zero four two."
        );
        assert_eq!(
            normalize_for_tts("Room 2000", &[]),
            "Room two thousand."
        );
        assert_eq!(
            normalize_for_tts("Do not deploy 2.15", &[]),
            "Do not deploy two point one five."
        );
    }

    #[test]
    fn glossary_handles_symbols_overlapping_keys_and_no_cascading() {
        let glossary = vec![
            ("C".to_string(), "C language".to_string()),
            ("C++".to_string(), "C plus plus".to_string()),
            ("C#".to_string(), "C sharp".to_string()),
            (".NET".to_string(), "dot net".to_string()),
            ("SQL".to_string(), "sequel".to_string()),
            ("sequel".to_string(), "SHOULD_NOT_CASCADE".to_string()),
        ];
        let out = normalize_for_tts("Use C++, C#, .NET, C, and SQL today", &glossary);
        assert_eq!(
            out,
            "Use C plus plus, C sharp, dot net, C language, and sequel today."
        );
    }
}

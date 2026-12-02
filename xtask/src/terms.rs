//! Banned terms: the names that tie the repository to the title it runs (its name, executable,
//! publisher, characters and places). The list holds salted BLAKE3 hashes only, so the
//! repository never spells a term out and a hit is reported by hash (docs/asset-policy.md,
//! "Banned terms"). The salt and the list come from #412.
//!
//! Text is read as words: runs of ASCII letters and digits, lowercased. A term is matched against
//! every run of up to [`SPAN`] whole words joined, so case, punctuation, `_`, `-` and a line break
//! with a comment prefix between its words do not hide it, and against every piece of one word,
//! so a term glued into a longer name is caught too.
//! shortcut: a term split mid-word and glued to its neighbours on both sides is missed.

use std::collections::{BTreeSet, HashSet};

const SALT: &str = "baremetal-policy-terms-v1";
/// Letters and digits a term has, at least and at most.
const MIN: usize = 4;
const MAX: usize = 24;
/// Words a term spans at most.
const SPAN: usize = 6;

/// Salted hashes of the banned terms. `cargo xtask policy --hash-term "<term>"` prints an entry.
pub const BANNED: &[&str] = &[
    "f1edf0714f9fe95866689d07a56620432d879a58fbb581c51ee4aa380213c3eb",
    "22da7b1c25fc5ce4b117ee624b209ca3b33f7fbeb498eb5976e73f05d14a500b",
    "e827aa200dc9172a5716fc305aa48aa3790b0c9c8f7133144f4a01eeea97c68b",
    "a25b94c718949008550c16433bc8326237feaf9ae311f22d83bee0e4c835c132",
    "8902010a8e9383f6d938c2547a4673f66d45a69113ace4db40678a37a321a1e1",
    "29f1a49a61ff3ad86f4e0f4b03b630c46a20b2da3703b60d03b4febdbe66e80d",
    "47edeee07d46ef1ea825ba86632da647a52a7931ec5d7e9589d6b4347a143787",
    "d59812eff11a1551c9bf57b96c9a6f4fabc5f43e88c50de123350af8bae08bbc",
    "94b95ac906d5c2199d86f698ace306b8f2ed5012638f46d8a1ad0ea3b3d8776c",
    "fa8b169c40f8b8073a60d091f505b02aad9c04616420893a1e6121643ef4a248",
    "3c6fc8975ff222e522e0036894b8654607304f87771bf4312b825ae5bfb7c29b",
    "4801f555408b410d21bdac26165031d975989f962df4d79af81c424baacadc4f",
];

fn hash(squashed: &str) -> blake3::Hash {
    blake3::hash(format!("{SALT}:{squashed}").as_bytes())
}

/// The list entry for `term`.
pub fn hash_term(term: &str) -> anyhow::Result<String> {
    let squashed: String = term
        .chars()
        .filter(char::is_ascii_alphanumeric)
        .map(|c| c.to_ascii_lowercase())
        .collect();
    anyhow::ensure!(
        (MIN..=MAX).contains(&squashed.len()),
        "a term has {MIN} to {MAX} letters and digits"
    );
    Ok(hash(&squashed).to_hex().to_string())
}

pub struct Terms {
    banned: HashSet<blake3::Hash>,
    /// Words whose pieces hold no term: most words repeat, and hashing pieces is the slow part.
    clean: HashSet<String>,
}

impl Terms {
    pub fn new(list: &[&str]) -> Self {
        let banned = list
            .iter()
            .map(|h| blake3::Hash::from_hex(h).expect("64 hex digits"))
            .collect();
        Self {
            banned,
            clean: HashSet::new(),
        }
    }

    /// Each banned term in `text`: the line it starts on and its hash's first 8 hex digits.
    pub fn find(&mut self, text: &str) -> Vec<(usize, String)> {
        let words = words(text);
        let mut hits = BTreeSet::new();
        let short = |h: blake3::Hash| h.to_hex()[..8].to_owned();
        for (i, (word, line)) in words.iter().enumerate() {
            if word.len() >= MIN && !self.clean.contains(word) {
                let found: Vec<_> = (MIN..=word.len().min(MAX))
                    .flat_map(|len| (0..=word.len() - len).map(move |at| &word[at..at + len]))
                    .map(hash)
                    .filter(|h| self.banned.contains(h))
                    .collect();
                if found.is_empty() {
                    self.clean.insert(word.clone());
                }
                hits.extend(found.into_iter().map(|h| (*line, short(h))));
            }
            let mut joined = word.clone();
            for (next, _) in words[i + 1..].iter().take(SPAN - 1) {
                joined.push_str(next);
                if joined.len() > MAX {
                    break;
                }
                let h = hash(&joined);
                if joined.len() >= MIN && self.banned.contains(&h) {
                    hits.insert((*line, short(h)));
                }
            }
        }
        hits.into_iter().collect()
    }
}

/// Runs of ASCII letters and digits, lowercased, with the 1-based line each starts on.
fn words(text: &str) -> Vec<(String, usize)> {
    let (mut words, mut word, mut line) = (Vec::new(), String::new(), 1);
    for c in text.chars().chain(['\n']) {
        if c.is_ascii_alphanumeric() {
            word.push(c.to_ascii_lowercase());
            continue;
        }
        if !word.is_empty() {
            words.push((std::mem::take(&mut word), line));
        }
        line += usize::from(c == '\n');
    }
    words
}

#[cfg(test)]
mod tests {
    use super::{Terms, hash_term};

    /// Made-up terms, hashed here: the tests hold no real one.
    fn terms() -> (Terms, String, String) {
        let (two, one) = (
            hash_term("Plover Quince").unwrap(),
            hash_term("zorbex").unwrap(),
        );
        (
            Terms::new(&[&two, &one]),
            two[..8].to_owned(),
            one[..8].to_owned(),
        )
    }

    #[test]
    fn a_term_is_found_through_case_punctuation_and_comment_lines() {
        let (mut t, two, one) = terms();
        for text in [
            "let plover_quince = 1;",
            "PLOVER-QUINCE",
            "struct PloverQuince;",
            "a Plover.Quince",
        ] {
            assert_eq!(t.find(text), [(1, two.clone())], "{text}");
        }
        assert_eq!(
            t.find("fn f() {}\n/// the plover\n/// quince table\n"),
            [(2, two.clone())]
        );
        assert_eq!(t.find("# plover\n# quince-runner\n"), [(1, two)]);
        assert_eq!(
            t.find("x\nmyZorbexHelper()"),
            [(2, one.clone())],
            "glued into a name"
        );
        assert_eq!(t.find("docs/Zorbex_notes.md"), [(1, one)]);
    }

    #[test]
    fn near_misses_pass() {
        let (mut t, ..) = terms();
        assert!(
            t.find("/// Plover counts.\nfn quince() {}\n// zorb_ox\nplover_x_quince\n")
                .is_empty()
        );
        assert!(hash_term("abc").is_err());
        assert_eq!(
            hash_term("Plover Quince").unwrap(),
            hash_term("plover_quince").unwrap()
        );
    }
}

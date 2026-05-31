use fancy_regex::Regex;

pub fn gpt4_regex() -> Regex {
    let pattern_str = r"<\|user\|>|<\|assistant\|>|<\|end\|>|'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+";
    Regex::new(pattern_str).expect("Invalid regex pattern")
}

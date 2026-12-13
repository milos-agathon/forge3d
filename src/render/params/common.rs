pub fn normalize_key(value: &str) -> String {
    crate::util::filter_collect(value.trim().to_ascii_lowercase().chars(), |c| {
        !matches!(c, '-' | '_' | ' ' | '.')
    })
}

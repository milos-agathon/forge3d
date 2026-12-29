use super::{generations, io, Generation};

fn record(sequence: u64) -> Generation {
    Generation {
        suffix: "json",
        sequence,
        path: format!(".key.json.{sequence:016x}.generation").into(),
    }
}

#[test]
fn retirement_during_metadata_lookup_invalidates_the_first_listing() {
    let mut reads = [
        Ok(vec![record(5)]),
        Err(io::ErrorKind::NotFound.into()),
        Ok(vec![record(5)]),
        Ok(vec![record(6)]),
        Ok(vec![record(6)]),
    ]
    .into_iter();
    let selected = generations(|| reads.next().unwrap()).unwrap();
    assert_eq!(selected[0].sequence, 6);
}

#[test]
fn a_buffered_listing_can_miss_both_old_and_new_markers_without_an_error() {
    let mut reads = [vec![], vec![record(6)], vec![record(6)]].into_iter();
    let selected = generations(|| Ok(reads.next().unwrap())).unwrap();
    assert_eq!(selected[0].sequence, 6);
}

#[test]
fn sustained_churn_and_inaccessible_records_return_explicit_errors() {
    let mut calls = 0;
    let unstable = generations(|| {
        calls += 1;
        Ok(vec![record(calls)])
    });
    assert_eq!(unstable.err().unwrap().kind(), io::ErrorKind::WouldBlock);
    assert_eq!(calls, 32);
    let denied = generations(|| Err(io::ErrorKind::PermissionDenied.into()));
    assert_eq!(
        denied.err().unwrap().kind(),
        io::ErrorKind::PermissionDenied
    );
}

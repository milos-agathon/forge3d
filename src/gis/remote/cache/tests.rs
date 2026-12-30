use super::{io, stable_read, Generation};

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
    let selected = stable_read(|| reads.next().unwrap()).unwrap();
    assert_eq!(selected[0].sequence, 6);
}

#[test]
fn a_buffered_listing_can_miss_both_old_and_new_markers_without_an_error() {
    let mut reads = [vec![], vec![record(6)], vec![record(6)]].into_iter();
    let selected = stable_read(|| Ok(reads.next().unwrap())).unwrap();
    assert_eq!(selected[0].sequence, 6);
}

#[test]
fn matching_incomplete_listings_are_retried_when_bodies_change() {
    let mut reads = [
        (vec![record(3)], 5),
        (vec![record(3)], 7),
        (vec![record(3), record(9)], 9),
        (vec![record(3), record(9)], 9),
    ]
    .into_iter();
    let (selected, _) = stable_read(|| Ok(reads.next().unwrap())).unwrap();
    assert_eq!(selected.last().unwrap().sequence, 9);
}

#[test]
fn sustained_churn_and_inaccessible_records_return_explicit_errors() {
    let mut calls = 0;
    let unstable = stable_read(|| {
        calls += 1;
        Ok(vec![record(calls)])
    });
    assert_eq!(unstable.err().unwrap().kind(), io::ErrorKind::WouldBlock);
    assert_eq!(calls, 32);
    let denied = stable_read::<()>(|| Err(io::ErrorKind::PermissionDenied.into()));
    assert_eq!(
        denied.err().unwrap().kind(),
        io::ErrorKind::PermissionDenied
    );
}

#[test]
fn an_unrelated_rename_error_is_returned_immediately() {
    let mut calls = 0;
    let result = super::install(|| {
        calls += 1;
        Err(io::ErrorKind::NotFound.into())
    });
    assert_eq!(calls, 1);
    assert_eq!(result.unwrap_err().kind(), io::ErrorKind::NotFound);
}

#[cfg(windows)]
#[test]
fn a_temporary_rename_denial_can_recover_but_permanent_denial_is_bounded() {
    for failures in [1, 3, 10] {
        let mut calls = 0;
        let result = super::install(|| {
            calls += 1;
            if calls <= failures {
                Err(io::Error::from_raw_os_error(5))
            } else {
                Ok(())
            }
        });
        assert_eq!(calls, (failures + 1).min(4));
        assert_eq!(
            result.err().and_then(|e| e.raw_os_error()),
            (failures >= 4).then_some(5)
        );
    }
}

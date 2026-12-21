use metro_sim::application::agent::plan_cost::{PublicRoutePreview, RouteMaskKey};
use pyo3::{exceptions::PyValueError, prelude::*};
use rayon::prelude::*;
use std::{cell::RefCell, collections::VecDeque};

type LineEdit = (usize, Vec<u64>, bool);

struct Entry {
    key: RouteMaskKey,
    edits: Vec<LineEdit>,
    mask: Vec<bool>,
}

thread_local! {
    static MASKS: RefCell<VecDeque<Entry>> = const { RefCell::new(VecDeque::new()) };
}

fn validate(preview: &PublicRoutePreview, edits: &[LineEdit]) -> Vec<bool> {
    let allowed = |(index, stops, closed): &LineEdit| preview.allows_line(*index, stops, *closed);
    if edits.len() < 12 {
        return edits.iter().map(allowed).collect();
    }
    edits.par_iter().with_min_len(3).map(allowed).collect()
}

#[pyfunction]
pub fn public_line_choices(
    py: Python<'_>,
    observation: &Bound<'_, PyAny>,
    edits: Vec<LineEdit>,
) -> PyResult<Vec<bool>> {
    let source = crate::objects::extract(observation)?;
    py.detach(move || -> Result<_, String> {
        let view = serde_json::from_value(source).map_err(|e| e.to_string())?;
        let preview = PublicRoutePreview::with_visible_occupied_tracks(&view)?;
        if edits.is_empty()
            || edits.len() > 1024
            || edits.iter().map(|e| e.1.len()).sum::<usize>() > 8192
        {
            return Ok(validate(&preview, &edits));
        }
        let key = preview.mask_key();
        MASKS.with_borrow_mut(|cache| {
            if let Some(i) = cache
                .iter()
                .position(|item| item.key == key && item.edits == edits)
            {
                let hit = cache.remove(i).unwrap();
                let mask = hit.mask.clone();
                cache.push_front(hit);
                return Ok(mask);
            }
            let mask = validate(&preview, &edits);
            cache.truncate(127);
            cache.push_front(Entry {
                key,
                edits,
                mask: mask.clone(),
            });
            Ok(mask)
        })
    })
    .map_err(PyValueError::new_err)
}

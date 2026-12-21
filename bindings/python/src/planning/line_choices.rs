use metro_sim::application::agent::plan_cost::{PublicRoutePreview, RouteMaskKey};
use pyo3::{exceptions::PyValueError, prelude::*};
use rayon::prelude::*;
use std::{collections::VecDeque, sync::Mutex};

type LineEdit = (usize, Vec<u64>, bool);

struct Entry {
    key: RouteMaskKey,
    edits: Vec<LineEdit>,
    mask: Vec<bool>,
}

static MASKS: Mutex<VecDeque<Entry>> = Mutex::new(VecDeque::new());

fn validate(preview: &PublicRoutePreview, edits: &[LineEdit]) -> Vec<bool> {
    let allowed = |(index, stops, closed): &LineEdit| preview.allows_line(*index, stops, *closed);
    if edits.len() < 12 {
        return edits.iter().map(allowed).collect();
    }
    edits.par_iter().with_min_len(3).map(allowed).collect()
}

fn city_mask((source, edits): (serde_json::Value, Vec<LineEdit>)) -> Result<Vec<bool>, String> {
    let view = serde_json::from_value(source).map_err(|e| e.to_string())?;
    let preview = PublicRoutePreview::with_visible_occupied_tracks(&view)?;
    if edits.is_empty()
        || edits.len() > 1024
        || edits.iter().map(|e| e.1.len()).sum::<usize>() > 8192
    {
        return Ok(validate(&preview, &edits));
    }
    let key = preview.mask_key();
    {
        let mut cache = MASKS.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(i) = cache
            .iter()
            .position(|item| item.key == key && item.edits == edits)
        {
            let hit = cache.remove(i).unwrap();
            let mask = hit.mask.clone();
            cache.push_front(hit);
            return Ok(mask);
        }
    }
    let mask = validate(&preview, &edits);
    let mut cache = MASKS.lock().unwrap_or_else(|e| e.into_inner());
    cache.truncate(127);
    cache.push_front(Entry {
        key,
        edits,
        mask: mask.clone(),
    });
    Ok(mask)
}

#[pyfunction]
pub fn public_line_choices(
    py: Python<'_>,
    requests: Vec<(Bound<'_, PyAny>, Vec<LineEdit>)>,
) -> PyResult<Vec<Vec<bool>>> {
    let cities = requests
        .into_iter()
        .map(|(observation, edits)| Ok((crate::objects::extract(&observation)?, edits)))
        .collect::<PyResult<Vec<_>>>()?;
    py.detach(move || {
        if cities.len() < 2 {
            cities
                .into_iter()
                .map(city_mask)
                .collect::<Result<Vec<_>, _>>()
        } else {
            cities.into_par_iter().map(city_mask).collect()
        }
    })
    .map_err(PyValueError::new_err)
}

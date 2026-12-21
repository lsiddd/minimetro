use metro_sim::application::agent::plan_cost::{PublicRoutePreview, RouteMaskKey};
use pyo3::{exceptions::PyValueError, prelude::*};
use rayon::prelude::*;
use std::{collections::VecDeque, sync::Mutex};

type LineEdit = (usize, Vec<u64>, bool);

struct Entry {
    key: RouteMaskKey,
    edits: Vec<LineEdit>,
    mask: Vec<bool>,
    slots: usize,
}

static MASKS: Mutex<VecDeque<Entry>> = Mutex::new(VecDeque::new());
const CACHE_SLOTS: usize = 128;

fn validate(preview: &PublicRoutePreview, edits: &[LineEdit]) -> Vec<bool> {
    let mut check = preview.line_validator();
    edits
        .iter()
        .map(|(i, stops, closed)| check(*i, stops, *closed))
        .collect()
}

fn city_mask((source, edits): (serde_json::Value, Vec<LineEdit>)) -> Result<Vec<bool>, String> {
    let view = serde_json::from_value(source).map_err(|e| e.to_string())?;
    let preview = PublicRoutePreview::with_visible_occupied_tracks(&view)?;
    let stops = edits.iter().map(|e| e.1.len()).sum::<usize>();
    let slots = edits.len().div_ceil(1024).max(stops.div_ceil(8192));
    if slots == 0 || slots > CACHE_SLOTS {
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
    cache.push_front(Entry {
        key,
        edits,
        mask: mask.clone(),
        slots,
    });
    let mut used = 0;
    if let Some(first_excess) = cache.iter().position(|entry| {
        used += entry.slots;
        used > CACHE_SLOTS
    }) {
        cache.truncate(first_excess);
    }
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

/// A sampled control needs only one legal witness per family until that family wins.
#[pyclass]
pub struct LineSupport {
    preview: PublicRoutePreview,
    edits: Vec<LineEdit>,
    families: Vec<u8>,
    sources: Vec<u8>,
    checked: Vec<Option<bool>>,
    #[pyo3(get)]
    representatives: Vec<usize>,
}

#[pymethods]
impl LineSupport {
    #[new]
    fn new(
        py: Python<'_>,
        observation: &Bound<'_, PyAny>,
        edits: Vec<LineEdit>,
        families: &[u8],
        sources: &[u8],
    ) -> PyResult<Self> {
        if families.len() != edits.len() || sources.len() != edits.len() {
            return Err(PyValueError::new_err(
                "expected a family and a source per line edit",
            ));
        }
        let source = crate::objects::extract(observation)?;
        let view =
            serde_json::from_value(source).map_err(|e| PyValueError::new_err(e.to_string()))?;
        let preview = PublicRoutePreview::with_visible_occupied_tracks(&view)
            .map_err(PyValueError::new_err)?;
        let mut checked = vec![None; edits.len()];
        let mut representatives = Vec::new();
        py.detach(|| {
            let mut check = preview.line_validator();
            let mut seen = [false; 256];
            for (i, (line, stops, closed)) in edits.iter().enumerate() {
                let family = families[i] as usize;
                if !seen[family] {
                    let ok = check(*line, stops, *closed);
                    checked[i] = Some(ok);
                    if ok {
                        seen[family] = true;
                        representatives.push(i);
                    }
                }
            }
        });
        Ok(Self {
            preview,
            edits,
            families: families.to_vec(),
            sources: sources.to_vec(),
            checked,
            representatives,
        })
    }

    fn matching(&mut self, py: Python<'_>, family: u8, source: Option<u8>) -> Vec<usize> {
        py.detach(|| {
            let mut check = None;
            let mut seen = [false; 256];
            let mut rows = Vec::new();
            for (i, (line, stops, closed)) in self.edits.iter().enumerate() {
                let src = self.sources[i];
                if self.families[i] != family || source.map_or(seen[src as usize], |s| s != src) {
                    continue;
                }
                let ok = self.checked[i].get_or_insert_with(|| {
                    let validate = check.get_or_insert_with(|| self.preview.line_validator());
                    validate(*line, stops, *closed)
                });
                if *ok {
                    seen[src as usize] = true;
                    rows.push(i);
                }
            }
            rows
        })
    }
}

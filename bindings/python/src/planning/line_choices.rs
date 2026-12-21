use metro_sim::application::agent::plan_cost::{PublicRoutePreview, RouteMaskKey};
use pyo3::{exceptions::PyValueError, prelude::*};
use rayon::prelude::*;
use std::{
    collections::VecDeque,
    sync::{Arc, Mutex},
};

type LineEdit = (usize, Vec<u64>, bool);

struct Entry {
    key: RouteMaskKey,
    edits: Vec<LineEdit>,
    mask: Vec<bool>,
    slots: usize,
}

static MASKS: Mutex<VecDeque<Entry>> = Mutex::new(VecDeque::new());
const CACHE_SLOTS: usize = 128;

fn validate(preview: PublicRoutePreview, edits: &[LineEdit]) -> Vec<bool> {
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
        return Ok(validate(preview, &edits));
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
    let mask = validate(preview, &edits);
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

struct Proposal {
    edit: LineEdit,
    family: u8,
    source: u8,
}

#[pyclass(frozen)]
pub struct LineEdits(Arc<[Proposal]>);

#[pymethods]
impl LineEdits {
    #[new]
    fn new(edits: Vec<LineEdit>, families: &[u8], sources: &[u8]) -> PyResult<Self> {
        if families.len() != edits.len() || sources.len() != edits.len() {
            return Err(PyValueError::new_err(
                "expected a family and a source per line edit",
            ));
        }
        Ok(Self(
            edits
                .into_iter()
                .enumerate()
                .map(|(i, edit)| Proposal {
                    edit,
                    family: families[i],
                    source: sources[i],
                })
                .collect(),
        ))
    }
}

type Validator = Box<dyn FnMut(usize, &[u64], bool) -> bool + Send>;

/// A sampled control needs only one legal witness per family until that family wins.
#[pyclass]
pub struct LineSupport {
    check: Mutex<Validator>,
    groups: Vec<Arc<[Proposal]>>,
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
        edits: Vec<PyRef<'_, LineEdits>>,
    ) -> PyResult<Self> {
        let source = crate::objects::extract(observation)?;
        let view =
            serde_json::from_value(source).map_err(|e| PyValueError::new_err(e.to_string()))?;
        let preview = PublicRoutePreview::with_visible_occupied_tracks(&view)
            .map_err(PyValueError::new_err)?;
        let groups: Vec<_> = edits.iter().map(|group| group.0.clone()).collect();
        let mut checked = vec![None; groups.iter().map(|g| g.len()).sum()];
        let mut representatives = Vec::new();
        let mut check = preview.line_validator();
        py.detach(|| {
            let mut seen = [false; 256];
            for (i, proposal) in groups.iter().flat_map(|g| g.iter()).enumerate() {
                let family = proposal.family as usize;
                if !seen[family] {
                    let (line, stops, closed) = &proposal.edit;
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
            check: Mutex::new(Box::new(check)),
            groups,
            checked,
            representatives,
        })
    }

    fn matching(&mut self, py: Python<'_>, family: u8, source: Option<u8>) -> Vec<usize> {
        py.detach(|| {
            let mut seen = [false; 256];
            let check = self.check.get_mut().unwrap_or_else(|e| e.into_inner());
            let mut rows = Vec::new();
            for (i, proposal) in self.groups.iter().flat_map(|g| g.iter()).enumerate() {
                let src = proposal.source;
                if proposal.family != family || source.map_or(seen[src as usize], |s| s != src) {
                    continue;
                }
                let (line, stops, closed) = &proposal.edit;
                let ok = self.checked[i].get_or_insert_with(|| check(*line, stops, *closed));
                if *ok {
                    seen[src as usize] = true;
                    rows.push(i);
                }
            }
            rows
        })
    }
}

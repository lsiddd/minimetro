//! Pack the public London station, line and train features in one contiguous matrix.
use pyo3::{exceptions::PyValueError, prelude::*, types::PyByteArray};

const WIDTH: usize = 52;
type Row = [f32; WIDTH];
type Station = (f64, f64, usize, Vec<usize>, f64, bool, f32);
type Route = (Vec<Option<usize>>, bool, f32);
type Train = (usize, f64, f64, f64, usize, f32, Vec<usize>);

fn demand(row: &mut Row, shapes: &[usize], single: bool) -> PyResult<()> {
    for &shape in shapes {
        let value = row[14..24]
            .get_mut(shape)
            .ok_or_else(|| PyValueError::new_err("invalid passenger shape"))?;
        // NumPy 2 keeps scalar additions in f32. Earlier versions promoted the sum.
        *value = if single {
            *value + 1.0 / 6.0
        } else {
            (f64::from(*value) + 1.0 / 6.0) as f32
        };
    }
    Ok(())
}

#[pyfunction]
pub fn london_entity_rows(
    py: Python<'_>,
    stations: Vec<Station>,
    lines: Vec<Route>,
    trains: Vec<Train>,
    single: bool,
) -> PyResult<Bound<'_, PyByteArray>> {
    if lines.len() > 7 {
        return Err(PyValueError::new_err("too many London lines"));
    }
    let mut rows = vec![[0_f32; WIDTH]; 1 + stations.len() + lines.len() + trains.len()];
    let (platforms, other) = rows[1..].split_at_mut(stations.len());
    let (routes, vehicles) = other.split_at_mut(lines.len());
    for (row, (x, y, shape, queue, pressure, interchange, age)) in
        platforms.iter_mut().zip(stations)
    {
        row[1] = 1.;
        *row[4..14]
            .get_mut(shape)
            .ok_or_else(|| PyValueError::new_err("invalid station shape"))? = 1.;
        demand(row, &queue, single)?;
        row[24..31].copy_from_slice(&[
            (x / 550.) as f32,
            (y / 550.) as f32,
            queue.len() as f32 / 8.,
            pressure as f32,
            f32::from(interchange),
            age,
            (1. / (1.05 - pressure) / 20.) as f32,
        ]);
    }
    let mut fleet = [0_usize; 7];
    for (row, (line, x, y, angle, carriages, age, passengers)) in vehicles.iter_mut().zip(trains) {
        *fleet
            .get_mut(line)
            .ok_or_else(|| PyValueError::new_err("invalid train line"))? += 1;
        row[3] = 1.;
        row[34 + line] = 1.;
        demand(row, &passengers, single)?;
        row[24..31].copy_from_slice(&[
            (x / 550.) as f32,
            (y / 550.) as f32,
            passengers.len() as f32 / 6.,
            carriages as f32 / 4.,
            angle.cos() as f32,
            angle.sin() as f32,
            age,
        ]);
    }
    for (j, (row, (positions, closed, age))) in routes.iter_mut().zip(lines).enumerate() {
        row[2] = 1.;
        row[34 + j] = 1.;
        let count = positions.len() as f32;
        row[26..31].copy_from_slice(&[
            count / 12.,
            fleet[j] as f32 / 4.,
            age,
            f32::from(closed),
            f32::from(positions.is_empty()),
        ]);
        let mut visible = 0;
        for (k, &position) in positions.iter().enumerate() {
            let Some(i) = position else { continue };
            let member = platforms
                .get_mut(i)
                .ok_or_else(|| PyValueError::new_err("invalid visible station"))?;
            visible += 1;
            for (total, &v) in row[4..26].iter_mut().zip(&member[4..26]) {
                *total += v;
            }
            row[31] = row[31].max(member[27]);
            member[34 + j] = 1.;
            if k == 0 || k + 1 == positions.len() {
                member[42] = 1.;
            }
        }
        if visible != 0 {
            for v in &mut row[4..14] {
                *v /= count;
            }
            for v in &mut row[14..24] {
                *v /= 3.;
            }
            for v in &mut row[24..26] {
                *v /= visible as f32;
            }
        }
    }
    let cells = rows.as_flattened();
    PyByteArray::new_with(py, size_of_val(cells), |bytes| {
        for (out, &value) in bytes.chunks_exact_mut(4).zip(cells) {
            out.copy_from_slice(&value.to_ne_bytes());
        }
        Ok(())
    })
}

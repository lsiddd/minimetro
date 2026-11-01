//! Explicit wire representations keep saves independent of Bevy's optional serializers.
use bevy::prelude::*;
use serde::{Deserialize, Deserializer, Serialize, Serializer, de::Error};
use std::collections::{HashMap, VecDeque};

#[derive(Clone, Copy, Serialize, Deserialize)]
#[serde(try_from = "[f32; 2]", into = "[f32; 2]")]
struct Vector(Vec2);
impl TryFrom<[f32; 2]> for Vector {
    type Error = &'static str;
    fn try_from(value: [f32; 2]) -> Result<Self, Self::Error> {
        let value = Vec2::from_array(value);
        value
            .is_finite()
            .then_some(Self(value))
            .ok_or("non-finite position")
    }
}
impl From<Vector> for [f32; 2] {
    fn from(value: Vector) -> Self {
        value.0.to_array()
    }
}
#[derive(Clone, Copy, Serialize, Deserialize)]
#[serde(try_from = "u64", into = "u64")]
struct Id(Entity);
impl TryFrom<u64> for Id {
    type Error = &'static str;
    fn try_from(value: u64) -> Result<Self, Self::Error> {
        Entity::try_from_bits(value)
            .map(Self)
            .ok_or("invalid entity identifier")
    }
}
impl From<Id> for u64 {
    fn from(value: Id) -> Self {
        value.0.to_bits()
    }
}
pub(crate) mod vec2 {
    use super::*;
    pub fn serialize<S: Serializer>(v: &Vec2, s: S) -> Result<S::Ok, S::Error> {
        Vector(*v).serialize(s)
    }
    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Vec2, D::Error> {
        Ok(Vector::deserialize(d)?.0)
    }
}
pub(crate) mod vec2s {
    use super::*;
    pub fn serialize<S: Serializer>(v: &[Vec2], s: S) -> Result<S::Ok, S::Error> {
        v.iter()
            .copied()
            .map(Vector)
            .collect::<Vec<_>>()
            .serialize(s)
    }
    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<Vec2>, D::Error> {
        Ok(Vec::<Vector>::deserialize(d)?
            .into_iter()
            .map(|v| v.0)
            .collect())
    }
}
pub(crate) mod ribbon {
    use super::*;
    pub fn serialize<S: Serializer>(v: &[[Vec2; 2]], s: S) -> Result<S::Ok, S::Error> {
        v.iter()
            .map(|v| v.map(Vector))
            .collect::<Vec<_>>()
            .serialize(s)
    }
    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<[Vec2; 2]>, D::Error> {
        Ok(Vec::<[Vector; 2]>::deserialize(d)?
            .into_iter()
            .map(|v| v.map(|v| v.0))
            .collect())
    }
}
pub(crate) mod trail {
    use super::*;
    pub fn serialize<S: Serializer>(
        v: &VecDeque<(f32, Vec2, f32)>,
        s: S,
    ) -> Result<S::Ok, S::Error> {
        v.iter()
            .map(|&(a, b, c)| (a, Vector(b), c))
            .collect::<Vec<_>>()
            .serialize(s)
    }
    pub fn deserialize<'de, D: Deserializer<'de>>(
        d: D,
    ) -> Result<VecDeque<(f32, Vec2, f32)>, D::Error> {
        Ok(Vec::<(f32, Vector, f32)>::deserialize(d)?
            .into_iter()
            .map(|(a, b, c)| (a, b.0, c))
            .collect())
    }
}
pub(crate) mod entity {
    use super::*;
    pub fn serialize<S: Serializer>(v: &Entity, s: S) -> Result<S::Ok, S::Error> {
        Id(*v).serialize(s)
    }
    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Entity, D::Error> {
        Ok(Id::deserialize(d)?.0)
    }
}
pub(crate) mod entities {
    use super::*;
    pub fn serialize<S: Serializer>(v: &[Entity], s: S) -> Result<S::Ok, S::Error> {
        v.iter().copied().map(Id).collect::<Vec<_>>().serialize(s)
    }
    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<Entity>, D::Error> {
        Ok(Vec::<Id>::deserialize(d)?
            .into_iter()
            .map(|v| v.0)
            .collect())
    }
}
pub(crate) mod option_entity {
    use super::*;
    pub fn serialize<S: Serializer>(v: &Option<Entity>, s: S) -> Result<S::Ok, S::Error> {
        v.map(Id).serialize(s)
    }
    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Option<Entity>, D::Error> {
        Ok(Option::<Id>::deserialize(d)?.map(|v| v.0))
    }
}
pub(crate) mod demand_clocks {
    use super::*;
    use crate::game::stations::Shape;
    pub fn serialize<S: Serializer>(
        v: &HashMap<(Entity, Shape), f32>,
        s: S,
    ) -> Result<S::Ok, S::Error> {
        let mut clocks = v
            .iter()
            .map(|(&(e, shape), &t)| (Id(e), shape, t))
            .collect::<Vec<_>>();
        clocks.sort_by_key(|(id, shape, _)| (id.0.to_bits(), *shape as u8));
        clocks.serialize(s)
    }
    pub fn deserialize<'de, D: Deserializer<'de>>(
        d: D,
    ) -> Result<HashMap<(Entity, Shape), f32>, D::Error> {
        let mut clocks = HashMap::new();
        for (id, shape, time) in Vec::<(Id, Shape, f32)>::deserialize(d)? {
            if !(0. ..1.).contains(&time) || clocks.insert((id.0, shape), time).is_some() {
                return Err(D::Error::custom("invalid demand clock"));
            }
        }
        Ok(clocks)
    }
}

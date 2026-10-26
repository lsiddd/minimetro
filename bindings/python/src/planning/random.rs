//! MT19937 draws from random.Random.getstate(), preserving Python proposal sampling.
//! Only integer sampling is used by the grammar; seeding stays owned by Python.
use std::collections::HashSet;

#[derive(Clone)]
pub struct Random {
    state: Vec<u32>,
    index: usize,
}
impl Random {
    pub fn new(mut state: Vec<u32>) -> Result<Self, String> {
        if state.len() != 625 || state[624] > 624 {
            return Err("invalid Python random state".into());
        }
        let index = state.pop().unwrap() as usize;
        Ok(Self { state, index })
    }
    fn word(&mut self) -> u32 {
        if self.index == 624 {
            for i in 0..624 {
                let y = (self.state[i] & 0x80000000) | (self.state[(i + 1) % 624] & 0x7fffffff);
                self.state[i] = self.state[(i + 397) % 624]
                    ^ (y >> 1)
                    ^ if y & 1 != 0 { 0x9908b0df } else { 0 };
            }
            self.index = 0;
        }
        let mut y = self.state[self.index];
        self.index += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c5680;
        y ^= (y << 15) & 0xefc60000;
        y ^= y >> 18;
        y
    }
    pub fn below(&mut self, n: usize) -> usize {
        assert!(n > 0 && n <= u32::MAX as usize);
        let bits = usize::BITS - n.leading_zeros();
        loop {
            let r = (self.word() >> (32 - bits)) as usize;
            if r < n {
                return r;
            }
        }
    }
    pub fn shuffle<T>(&mut self, values: &mut [T]) {
        for i in (1..values.len()).rev() {
            let j = self.below(i + 1);
            values.swap(i, j);
        }
    }
    pub fn sample<T: Clone>(&mut self, values: &[T], k: usize) -> Vec<T> {
        let n = values.len();
        assert!(k <= n);
        let mut setsize = 21;
        if k > 5 {
            let mut p = 4;
            while p < k * 3 {
                p *= 4;
            }
            setsize += p;
        }
        if n <= setsize {
            let mut pool = values.to_vec();
            (0..k)
                .map(|i| {
                    let j = self.below(n - i);
                    let v = pool[j].clone();
                    pool[j] = pool[n - i - 1].clone();
                    v
                })
                .collect()
        } else {
            let mut seen = HashSet::new();
            (0..k)
                .map(|_| {
                    let mut j = self.below(n);
                    while !seen.insert(j) {
                        j = self.below(n);
                    }
                    values[j].clone()
                })
                .collect()
        }
    }
}

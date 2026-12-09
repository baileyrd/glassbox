#[derive(Clone, Debug)]
pub struct Neuron {
    pub weights: [f32; 2],
    pub bias: f32,
    // Retained forward state for glass-box inspection
    pub last_z: f32,
    pub last_a: f32,
}

#[derive(Debug)]
pub struct StepTelemetry {
    pub epoch: usize,
    pub loss: f32,
    pub weights: [f32; 2],
    pub bias: f32,
    pub grad_w: [f32; 2],
    pub grad_b: f32,
}

pub trait Observer {
    fn on_step(&mut self, net: &Neuron, step: &StepTelemetry);
}

impl Neuron {
    pub fn new(w1: f32, w2: f32, bias: f32) -> Self {
        Self { weights: [w1, w2], bias, last_z: 0.0, last_a: 0.0 }
    }

    pub fn predict(&self, x: [f32; 2]) -> f32 {
        let z = self.weights[0] * x[0] + self.weights[1] * x[1] + self.bias;
        1.0 / (1.0 + (-z).exp()) // Sigmoid
    }

    pub fn forward(&mut self, x: [f32; 2]) -> f32 {
        self.last_z = self.weights[0] * x[0] + self.weights[1] * x[1] + self.bias;
        self.last_a = 1.0 / (1.0 + (-self.last_z).exp());
        self.last_a
    }
}

pub struct AsciiObserver {
    pub sample_every: usize,
}

impl Observer for AsciiObserver {
    fn on_step(&mut self, neuron: &Neuron, t: &StepTelemetry) {
        if t.epoch % self.sample_every != 0 {
            return;
        }
        println!(
            "\n=== Epoch {:>3} | Loss: {:.4} | w: [{:+.2}, {:+.2}] b: {:+.2} | grad: [{:+.3}, {:+.3}, {:+.3}] ===",
            t.epoch, t.loss, t.weights[0], t.weights[1], t.bias, t.grad_w[0], t.grad_w[1], t.grad_b
        );

        // Render 2D input space [0.0, 1.0] x [0.0, 1.0]
        // '.' = ~0.0, ':' = low, '#' = decision boundary (a ~ 0.5), 'o' = high, '@' = ~1.0
        for row in (0..=8).rev() {
            let y = row as f32 / 8.0;
            print!("y={:.2} | ", y);
            for col in 0..=16 {
                let x = col as f32 / 16.0;
                let a = neuron.predict([x, y]);
                let glyph = match a {
                    v if v < 0.20 => '.',
                    v if v < 0.45 => ':',
                    v if v <= 0.55 => '#', // Exact hyperplane where z ≈ 0
                    v if v < 0.80 => 'o',
                    _ => '@',
                };
                print!("{} ", glyph);
            }
            println!();
        }
        println!("         0.0             0.5             1.0 (x)");
    }
}

fn main() {
    // Deliberately backwards starting weights so we can watch the boundary flip
    let mut neuron = Neuron::new(-0.8, 0.3, 0.2);
    let mut observer = AsciiObserver { sample_every: 40 };

    // Try changing targets to [0.0, 1.0, 1.0, 0.0] (XOR) to watch linear failure live!
    let dataset: [([f32; 2], f32); 4] = [
        ([0.0, 0.0], 0.0),
        ([0.0, 1.0], 0.0),
        ([1.0, 0.0], 0.0),
        ([1.0, 1.0], 1.0),
    ];

    let lr = 1.2;

    for epoch in 0..=160 {
        let mut total_loss = 0.0;
        let mut grad_w = [0.0_f32; 2];
        let mut grad_b = 0.0_f32;

        for &(x, target) in &dataset {
            let a = neuron.forward(x);
            let a_clamped = a.clamp(1e-6, 1.0 - 1e-6);
            // Binary Cross-Entropy loss; derivative dL/dz simplifies cleanly to (a - target)
            total_loss += -(target * a_clamped.ln() + (1.0 - target) * (1.0 - a_clamped).ln());

            let dz = a - target;
            grad_w[0] += dz * x[0];
            grad_w[1] += dz * x[1];
            grad_b += dz;
        }

        let n = dataset.len() as f32;
        grad_w[0] /= n;
        grad_w[1] /= n;
        grad_b /= n;
        total_loss /= n;

        observer.on_step(
            &neuron,
            &StepTelemetry {
                epoch,
                loss: total_loss,
                weights: neuron.weights,
                bias: neuron.bias,
                grad_w,
                grad_b,
            },
        );

        neuron.weights[0] -= lr * grad_w[0];
        neuron.weights[1] -= lr * grad_w[1];
        neuron.bias -= lr * grad_b;
    }
}

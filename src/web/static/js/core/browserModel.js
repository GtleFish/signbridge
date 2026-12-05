const sigmoid = value => 1 / (1 + Math.exp(-value));

function affine(input, kernel, bias, units) {
  const output = new Float32Array(units);
  for (let unit = 0; unit < units; unit++) {
    let value = bias[unit];
    const offset = unit * input.length;
    for (let feature = 0; feature < input.length; feature++) {
      value += input[feature] * kernel[offset + feature];
    }
    output[unit] = value;
  }
  return output;
}

function lstm(sequence, { units, kernel, recurrent, bias }) {
  const hidden = new Float32Array(units);
  const cell = new Float32Array(units);
  return sequence.map(input => {
    const gates = affine(input, kernel, bias, 4 * units);
    for (let gate = 0; gate < gates.length; gate++) {
      let value = gates[gate];
      const offset = gate * units;
      for (let unit = 0; unit < units; unit++) value += hidden[unit] * recurrent[offset + unit];
      gates[gate] = value;
    }
    for (let i = 0; i < units; i++) {
      cell[i] = sigmoid(gates[units + i]) * cell[i]
        + sigmoid(gates[i]) * Math.tanh(gates[2 * units + i]);
      hidden[i] = sigmoid(gates[3 * units + i]) * Math.tanh(cell[i]);
    }
    return hidden.slice();
  });
}

export function readBrowserModel(buffer) {
  const headerSize = new DataView(buffer).getUint32(0, true);
  const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 4, headerSize)));
  const weights = new Float32Array(buffer, 4 + headerSize);
  let cursor = 0;
  function take(count) {
    const array = weights.subarray(cursor, cursor + count);
    cursor += count;
    return array;
  }

  const layers = header.layers.map(({ inputs, units }, index) => {
    const gates = index < 2 ? 4 * units : units;
    const kernel = take(inputs * gates);
    const recurrent = index < 2 ? take(units * gates) : null;
    return { units, kernel, recurrent, bias: take(gates) };
  });
  if (cursor !== weights.length) throw new Error("Invalid browser model weights");

  return {
    steps: header.steps,
    labels: header.labels,
    predict(features) {
      const [first, second, dense, classifier] = layers;
      const last = lstm(lstm(features, first), second).at(-1);
      const activated = affine(last, dense.kernel, dense.bias, dense.units).map(value => Math.max(0, value));
      const logits = affine(activated, classifier.kernel, classifier.bias, classifier.units);
      const maximum = Math.max(...logits);
      const probabilities = logits.map(value => Math.exp(value - maximum));
      const total = probabilities.reduce((sum, value) => sum + value, 0);
      return probabilities.map(value => value / total);
    },
  };
}

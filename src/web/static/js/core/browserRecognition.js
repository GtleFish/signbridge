import { readBrowserModel } from "./browserModel.js";

const FRAME_STEP = 1 / 30;
const MAX_GAP = 0.1;
const MIN_CONFIDENCE = 0.8;

export function createGestureClassifier(model) {
  let previous;
  let lastTime;
  let nextTime;
  let windows = 0;
  const positions = [];
  const totals = new Float64Array(model.labels.length);
  const votes = new Uint32Array(model.labels.length);
  const scores = new Float64Array(model.labels.length);

  function classifyWindow() {
    const features = positions.map((current, index) => {
      const vector = new Float32Array(252);
      vector.set(current);
      if (index) {
        const prior = positions[index - 1];
        for (let i = 0; i < 126; i++) vector[126 + i] = current[i] - prior[i];
      }
      return vector;
    });
    const probabilities = model.predict(features);
    if (!probabilities.every(Number.isFinite)) return;
    let winner = 0;
    probabilities.forEach((score, index) => {
      totals[index] += score;
      if (score > probabilities[winner]) winner = index;
    });
    windows++;
    if (probabilities[winner] >= MIN_CONFIDENCE) {
      votes[winner]++;
      scores[winner] += probabilities[winner];
    }
  }

  return {
    track(hands, time) {
      if (!hands.length) {
        previous = undefined;
        positions.length = 0;
        return;
      }
      const current = new Float32Array(126);
      hands.slice(0, 2).forEach((hand, index) => {
        hand.forEach(({ x, y, z }, point) => current.set([x, y, z], index * 63 + point * 3));
      });
      if (!previous || time - lastTime > MAX_GAP) {
        positions.length = 0;
        positions.push(current);
        nextTime = time + FRAME_STEP;
      } else if (time > lastTime) {
        const hadHand = [previous.subarray(0, 63).some(Boolean), previous.subarray(63).some(Boolean)];
        const hasHand = [current.subarray(0, 63).some(Boolean), current.subarray(63).some(Boolean)];
        let sampled = false;
        while (nextTime <= time + 1e-8) {
          const fraction = Math.min(1, (nextTime - lastTime) / (time - lastTime));
          const nearest = fraction < 0.5 ? previous : current;
          const sample = nearest.slice();
          for (let hand = 0; hand < 2; hand++) {
            if (!hadHand[hand] || !hasHand[hand]) continue;
            for (let i = hand * 63; i < (hand + 1) * 63; i++) {
              sample[i] = previous[i] + fraction * (current[i] - previous[i]);
            }
          }
          positions.push(sample);
          if (positions.length > model.steps) positions.shift();
          nextTime += FRAME_STEP;
          sampled = true;
        }
        if (sampled && positions.length === model.steps) classifyWindow();
      }
      previous = current;
      lastTime = time;
    },
    decide() {
      const winner = totals.indexOf(Math.max(...totals));
      const label = model.labels[winner];
      if (windows < 3 || label === "BACKGROUND" || votes[winner] < 2 || votes[winner] <= windows / 2) {
        return null;
      }
      return { label, confidence: scores[winner] / votes[winner] };
    },
  };
}

async function download(url, signal) {
  const response = await fetch(url, { signal });
  if (!response.ok) throw new Error("Không tải được dữ liệu nhận diện.");
  return response.arrayBuffer();
}

export async function loadBrowserRecognition(onProgress = () => {}, signal = new AbortController().signal) {
  onProgress("Đang tải bộ nhận diện trên thiết bị này…");
  const [vision, weights, handModel] = await Promise.all([
    import("/browser/vision/vision_bundle.mjs"),
    download("/browser/vsl", signal),
    download("/browser/hand_landmarker.task", signal),
  ]);
  signal.throwIfAborted();
  onProgress("Đang khởi động MediaPipe trên thiết bị này…");
  const model = readBrowserModel(weights);
  const fileset = await vision.FilesetResolver.forVisionTasks("/browser/vision/wasm");
  signal.throwIfAborted();
  const landmarker = await vision.HandLandmarker.createFromOptions(fileset, {
    baseOptions: { modelAssetBuffer: new Uint8Array(handModel), delegate: "CPU" },
    runningMode: "VIDEO",
    numHands: 2,
    minHandDetectionConfidence: 0.5,
    minHandPresenceConfidence: 0.5,
    minTrackingConfidence: 0.5,
  });
  if (signal.aborted) {
    landmarker.close();
    signal.throwIfAborted();
  }
  return { model, landmarker, connections: vision.HandLandmarker.HAND_CONNECTIONS };
}

import { createPollingSocket } from "./socketPolling.js";

export function connectCounter(role, { onSnapshot, onRecognition, onConnection, onStaffReceived }) {
  const socket = createPollingSocket(role, {
    onConnection,
    onEvent(event, data) {
      if (event === "conversation") onSnapshot(data);
      if (event === "recognition") onRecognition(data);
      if (event === "staff_received") onStaffReceived?.(data);
    },
  });

  return {
    beginGesture: (expectedLabel = null) => socket.send("begin_gesture", { expectedLabel }),
    sendPrediction: prediction => socket.send("browser_prediction", prediction),
    finishGesture: (savingClip = false) => socket.send("finish_gesture", {}, savingClip ? 12000 : undefined),
    editRequest: (action, signId) => socket.send("edit_request", { action, signId }),
    submitRequest: (signIds, measurementId) => socket.send("submit_request", { signIds, measurementId }),
    acknowledgeRequest: turnId => socket.send("staff_received", { turnId }),
    suggestReply: turnId => socket.send("suggest_reply", { turnId }),
    sendReply: async data => (await socket.send("staff_reply", data))?.ok === true,
    mockSign: async label => (await socket.send("mock_sign", { label }))?.ok === true,
  };
}

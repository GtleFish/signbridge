import { createPollingSocket } from "./socketPolling.js";

export function connectCounter(role, { onSnapshot, onRecognition, onConnection }) {
  const socket = createPollingSocket(role, {
    onConnection,
    onEvent(event, data) {
      if (event === "conversation") onSnapshot(data);
      if (event === "recognition") onRecognition(data);
    },
  });

  return {
    beginGesture: () => socket.send("begin_gesture", {}),
    finishGesture: () => socket.send("finish_gesture", {}),
    sendReply: async data => (await socket.send("staff_reply", data))?.ok === true,
    mockSign: async label => (await socket.send("mock_sign", { label }))?.ok === true,
  };
}

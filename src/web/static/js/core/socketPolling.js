/*
 * Local Socket.IO client for SignBridge: Engine.IO v4 HTTP polling,
 * default Socket.IO v5 namespace, JSON events and acknowledgements.
 */
const SEPARATOR = String.fromCharCode(30);
const RECONNECT_MS = 1000;
const ACK_MS = 2000;

export function createPollingSocket(role, { onConnection, onEvent }) {
  const room = new URLSearchParams(globalThis.location.search).get("room") ?? "default";
  let active = null;
  let nextAck = 0;

  function openSession() {
    const controller = new AbortController();
    const session = {
      controller, sid: null, connected: false, acks: new Map(),
      queuedEvents: [], postQueue: Promise.resolve(), pollTimeout: 5000,
    };
    active = session;

    async function request(body) {
      const url = new URL("/socket.io/", globalThis.location.href);
      url.searchParams.set("EIO", "4");
      url.searchParams.set("transport", "polling");
      if (session.sid) url.searchParams.set("sid", session.sid);
      const response = await fetch(url, {
        method: body === undefined ? "GET" : "POST",
        body,
        headers: body === undefined ? {} : { "Content-Type": "text/plain;charset=UTF-8" },
        cache: "no-store",
        signal: AbortSignal.any([controller.signal, AbortSignal.timeout(session.pollTimeout)]),
      });
      if (!response.ok) throw new Error("Socket.IO transport error");
      return response.text();
    }

    session.post = packet => {
      session.postQueue = session.postQueue.then(() => request(packet)).catch(() => controller.abort());
    };

    function receive(packet) {
      if (packet[0] === "0" && !session.sid) {
        const handshake = JSON.parse(packet.slice(1));
        if (typeof handshake.sid !== "string" || !handshake.sid) throw new Error("Invalid session");
        session.sid = handshake.sid;
        session.pollTimeout = handshake.pingInterval + handshake.pingTimeout + 2000;
        session.post("40" + JSON.stringify({ role, room }));
      } else if (packet[0] === "2") {
        session.post("3" + packet.slice(1));
      } else if (packet[0] === "1" || packet.startsWith("41") || packet.startsWith("44")) {
        controller.abort();
      } else if (packet.startsWith("40") && !session.connected) {
        session.connected = true;
        onConnection(true);
        for (const [event, data] of session.queuedEvents) onEvent(event, data);
        session.queuedEvents = [];
      } else if (packet.startsWith("42")) {
        const [event, data] = JSON.parse(packet.slice(2));
        if (session.connected) onEvent(event, data);
        else session.queuedEvents.push([event, data]);
      } else if (packet.startsWith("43")) {
        const ack = /^43(\d+)(\[.*)$/s.exec(packet);
        if (ack) session.acks.get(Number(ack[1]))?.(JSON.parse(ack[2])[0]);
      }
    }

    async function poll() {
      try {
        while (!controller.signal.aborted) {
          const payload = await request();
          for (const packet of payload.split(SEPARATOR)) {
            if (!controller.signal.aborted) receive(packet);
          }
        }
      } catch {
        controller.abort();
      } finally {
        for (const complete of session.acks.values()) complete(false);
        if (active === session) active = null;
        onConnection(false);
        setTimeout(openSession, RECONNECT_MS);
      }
    }

    void poll();
  }

  openSession();
  return {
    send(event, data, ackTimeout = ACK_MS) {
      const session = active;
      if (!session?.connected || session.controller.signal.aborted) return Promise.resolve(false);
      const id = nextAck++;
      return new Promise(resolve => {
        const timer = setTimeout(() => finish(false), ackTimeout);
        function finish(ok) {
          clearTimeout(timer);
          session.acks.delete(id);
          resolve(ok);
        }
        session.acks.set(id, finish);
        session.post("42" + id + JSON.stringify([event, data]));
      });
    },
  };
}

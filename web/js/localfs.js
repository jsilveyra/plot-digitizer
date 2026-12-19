// Reading and writing real files through the launcher that serves the app.
//
// Chrome and Edge have the File System Access API: a real save dialog, and a
// handle that can be written again, so Save overwrites the file the project
// came from. Firefox and Safari have neither, and a web page has no other way
// to reach the disk, so every save there is a fresh download.
//
// When the app is served by its own launcher (tools/serve.py, tools/serve.ps1)
// the server stands in for that API: it opens the desktop's file dialog and
// writes what the page sends to the path chosen there. The page never names a
// path. It asks for a dialog, gets a token back, and writes through the token,
// so nothing it can send reaches a file the user did not pick.
//
// A hosted copy answers none of this, and the app keeps to downloads.

let available = null;   // null until asked, then true or false

/**
 * Whether the launcher behind this page offers file dialogs.
 *
 * Asked once, at startup, so that Save and Export already know which way they
 * go by the time anybody presses them. Anything unexpected counts as "no": the
 * download path always works.
 */
export async function probe() {
  if (available !== null) return available;
  try {
    const res = await fetch("./__local", { cache: "no-store" });
    available = res.ok && !!(await res.json()).dialogs;
  } catch {
    available = false;
  }
  return available;
}

/** What probe() last answered, without asking again. */
export function isAvailable() {
  return available === true;
}

async function post(path, body) {
  const res = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const answer = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(answer.error || `The launcher refused (${res.status}).`);
  return answer;
}

/**
 * Ask where to save through the desktop's own dialog.
 * Returns {token, name, path}, or null if the dialog was canceled.
 */
export async function pickSave(kind, suggested) {
  const answer = await post("./__pick", { mode: "save", kind, suggested });
  return answer.canceled ? null : answer;
}

/**
 * Ask which file to open. Returns {token, name, path, file}, or null.
 * The bytes come back with the answer, so the page needs no second request.
 */
export async function pickOpen(kind = "project") {
  const answer = await post("./__pick", { mode: "open", kind });
  if (answer.canceled) return null;
  return { ...answer, file: new File([base64ToBytes(answer.data || "")], answer.name) };
}

/** Write text or bytes to a path a dialog handed out. */
export async function write(token, data) {
  const bytes = typeof data === "string" ? new TextEncoder().encode(data) : data;
  return post("./__write", { token, data: bytesToBase64(bytes) });
}

// btoa works on a binary string, so the bytes go over in chunks: spreading a
// multi-megabyte array into String.fromCharCode at once overflows the argument
// stack, and a project carries its figure inline.
function bytesToBase64(bytes) {
  const CHUNK = 0x8000;
  let binary = "";
  for (let i = 0; i < bytes.length; i += CHUNK) {
    binary += String.fromCharCode(...bytes.subarray(i, i + CHUNK));
  }
  return btoa(binary);
}

function base64ToBytes(text) {
  const binary = atob(text);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
  return bytes;
}

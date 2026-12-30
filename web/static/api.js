// Talking to the server. Every failure becomes an Error with a message for the user.

const LOST = "The solver is not answering. Is it still running?";

export async function ask(method, path, body, signal) {
  let answer;
  try {
    answer = await fetch(path, { method, body, signal });
  } catch (error) {
    throw error.name === "AbortError" ? error : new Error(LOST);
  }
  const data = await answer.json();
  if (!answer.ok) throw new Error(sentence(data.error));
  return data;
}

export const post = (path, data, signal) => ask("POST", path, JSON.stringify(data), signal);

// The lines of an answer that comes bit by bit.
export async function* follow(path, data, signal) {
  let answer;
  try {
    answer = await fetch(path, { method: "POST", body: JSON.stringify(data), signal });
  } catch (error) {
    throw error.name === "AbortError" ? error : new Error(LOST);
  }
  if (!answer.ok) throw new Error(sentence((await answer.json()).error));
  const reader = answer.body.pipeThrough(new TextDecoderStream()).getReader();
  let rest = "";
  for (;;) {
    const { done, value } = await reader.read();
    if (done) return;
    const lines = (rest + value).split("\n");
    rest = lines.pop();
    for (const line of lines) {
      const data = JSON.parse(line);
      if (data.error) throw new Error(sentence(data.error));
      yield data;
    }
  }
}

export function sentence(text) {
  return text.charAt(0).toUpperCase() + text.slice(1) + (/[.!?]$/.test(text) ? "" : ".");
}

export const number = (value) => value.toLocaleString("en-GB");
export const plural = (count, one, many = one + "s") => `${number(count)} ${count === 1 ? one : many}`;
export const $ = (id) => document.getElementById(id);

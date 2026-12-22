import assert from 'node:assert/strict'
import { mkdtemp, readdir, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { test } from 'node:test'
import { apply } from '../packages/dsh-decision-recorder/lib/index.js'
import { readTrace } from './read-trace.mjs'

const text = text => ({ type: 'text', text })
const image = attachmentId => ({ type: 'image', attachment: { attachmentId } })
const stop = { type: 'finish', reason: { kind: 'stop' } }
const tool = name => ({ name, description: name, parameters: { type: 'object' } })

async function harness(t) {
  const directory = await mkdtemp(join(tmpdir(), 'decisions-'))
  t.after(() => rm(directory, { recursive: true, force: true }))
  const listeners = {}
  const ctx = {
    on(event, fn) { listeners[event] = fn },
    llm: {
      resolveModelInfo: async (_, model) => model === 'text' ? { inputModalities: ['text'] } : {},
      imageRequestTarget: () => ({}),
    },
    attachments: {
      async readImageRequest({ attachmentId }) {
        return { data: Buffer.from(attachmentId.slice(0, 1)), mediaType: 'image/png' }
      },
    },
  }
  apply(ctx, { directory, profile: 'ego' })
  const step = step => listeners['session/event']({ id: 'session' }, { type: 'step/start', data: { turn: 1, step } })
  const stream = (options, next) => listeners['llm/stream']({
    provider: 'fixture', model: 'vision', sessionId: 'session', messages: [], ...options,
  }, next)
  async function send(options, chunks = [stop]) {
    assert.deepEqual(await Array.fromAsync(stream(options, async function* () { yield* chunks })), chunks)
  }
  step(1)
  return { directory, send, step, stream, ctx }
}

test('each step retains its own history and tools, with ordered references to unique image bytes', async t => {
  const { directory, step, send } = await harness(t)
  const content = [text('original'), image('a1'), image('b'), image('a2')]
  await send({ messages: [{ role: 'user', content }], tools: [tool('Observe')] })
  await send({ purpose: 'compaction', system: 'auxiliary' })
  step(2)
  await send({ system: 'new system', messages: [{ role: 'user', content: [text('summary')] }], tools: [tool('Plan')] })
  step(3)
  await send({ model: 'text', messages: [{ role: 'user', content }] })
  const { read, directory: dir } = await readTrace(directory)
  const requests = await read('requests')
  assert.deepEqual(requests.map(r => r.step), [1, 2, 3])
  const [first, second, third] = requests
  assert.deepEqual(first.tools, [tool('Observe')])
  assert.deepEqual(second.tools, [tool('Plan')])
  assert.equal(second.system, 'new system')
  assert.deepEqual(second.messages[0].content, [text('summary')])
  const [original, a, b, again] = first.messages[0].content
  assert.deepEqual(original, text('original'))
  assert.equal(a.sha256, again.sha256)
  assert.notEqual(a.sha256, b.sha256)
  assert.deepEqual((await readdir(join(dir, 'images'))).sort(), [a.sha256, b.sha256].sort())
  assert.ok(third.messages[0].content.every(b => b.type === 'text'))
})

test('private blocks, adapter metadata and credentials stay out of visible decisions', async t => {
  const { directory, send } = await harness(t)
  await send({ system: 'Bearer hidden-key', apiKey: 'hidden-key', messages: [
    { role: 'assistant', replayState: 'hidden-state', content: [{ type: 'reasoning', text: 'hidden-thought' }, text('ok')] },
  ] }, [
    { type: 'reasoning-delta', index: 0, text: 'hidden-output' },
    { type: 'text-delta', index: 1, text: 'done' },
    { type: 'usage', usage: { inputTokens: 5, outputTokens: 2, extra: 'hidden-usage' } },
    { ...stop, replayState: 'hidden-replay' },
  ])
  const { read } = await readTrace(directory)
  const [request] = await read('requests')
  const [response] = await read('responses')
  assert.doesNotMatch(JSON.stringify([request, response]), /hidden/)
  assert.deepEqual(response.content, [text('done')])
  assert.deepEqual(response.usage, { inputTokens: 5, outputTokens: 2 })
  assert.ok(response.elapsedMs >= 0)
})

test('abort, early stream close and provider exceptions retain separate attempts and propagate', async t => {
  const { directory, stream } = await harness(t)
  const controller = new AbortController()
  const partial = { type: 'text-delta', index: 0, text: 'prefix' }
  await Array.fromAsync(stream({ signal: controller.signal }, async function* () { yield partial; controller.abort() }))
  const iterator = stream({}, async function* () { yield partial; yield stop })
  await iterator.next()
  await iterator.return()
  await assert.rejects(Array.fromAsync(stream({}, async function* () { throw new Error('hidden') })), /hidden/)
  const { read } = await readTrace(directory)
  const responses = await read('responses')
  assert.deepEqual(responses.map(r => r.attempt), [1, 2, 3])
  assert.deepEqual(responses.map(r => r.finish), ['aborted', 'interrupted', 'error'])
  assert.deepEqual(responses[0].content, [text('prefix')])
  assert.doesNotMatch(JSON.stringify(responses), /hidden/)
})

test('an unavailable image marks only that attempt incomplete and leaves stream delivery intact', async t => {
  const { ctx, directory, send, step } = await harness(t)
  const warning = t.mock.method(console, 'warn', () => {})
  ctx.attachments.readImageRequest = async () => { throw new Error('hidden adapter error') }
  await send({ messages: [{ role: 'user', content: [image('missing')] }] })
  step(2)
  await send({ messages: [{ role: 'user', content: [text('recovered')] }] })
  const { read } = await readTrace(directory)
  const [first, second] = await read('requests')
  assert.equal(first.incomplete, true)
  assert.deepEqual(second.messages[0].content, [text('recovered')])
  assert.equal((await read('responses')).length, 2)
  assert.equal(warning.mock.callCount(), 1)
  assert.doesNotMatch(warning.mock.calls[0].arguments[0], /hidden/)
})

test('tool history preserves deferred additions and removals for providers that support them', async t => {
  const { ctx, directory, send } = await harness(t)
  ctx.llm.resolveModelInfo = async () => ({ toolUpdate: 'in-history' })
  const content = [{ type: 'tool-removal', toolName: 'Observe' }, { type: 'tool-addition', toolName: 'Plan' }]
  await send({ messages: [{ id: 'change', role: 'developer', content }], tools: [tool('Plan')],
    toolHistory: { tools: [tool('Observe')], updates: [{ messageId: 'change', additions: [tool('Plan')] }] } })
  const { read } = await readTrace(directory)
  const [request] = await read('requests')
  assert.deepEqual(request.messages[0].content, content)
  assert.deepEqual(request.tools, [tool('Observe'), { ...tool('Plan'), deferLoading: true }])
})

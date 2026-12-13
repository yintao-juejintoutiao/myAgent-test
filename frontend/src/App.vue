<script setup lang="ts">
import { nextTick, onMounted, ref, watch } from 'vue'
import { DeleteOutlined, PlusOutlined } from '@ant-design/icons-vue'
import { message } from 'ant-design-vue'
import MarkdownIt from 'markdown-it'
import hljs from 'highlight.js'
import 'highlight.js/styles/github.css'

const API_BASE = 'http://127.0.0.1:8000'  // 后端真实接口地址

type Role = 'user' | 'ai'

interface ChatMessage {
  role: Role
  content: string
  toolName?: string
  status?: string
}

interface SessionItem {
  id: string
  title: string
  created_at?: string
}

interface BackendMessage extends ChatMessage {
  id: number
  session_id: string
  created_at: string
}

type StreamEvent =
  | { type: 'tool_call'; name: string; args: Record<string, unknown> }
  | { type: 'tool_result'; content: string }
  | { type: 'text'; content: string }
  | { type: 'interrupt'; message: string }
  | { type: 'end'; content: string }

const messages = ref<ChatMessage[]>([])
const inputValue = ref('')
const loading = ref(false)
const historyLoading = ref(false)
const currentSessionId = ref('')
const interruptModalVisible = ref(false)
const isWaitingForApproval = ref(false)
const approvalThreadId = ref('')  // 当前审批弹窗绑定的 thread_id，禁止跨会话串号
const restorableInput = ref('')  // 弹窗抢占输入前暂存用户内容，弹窗出现后恢复
const scrollContainer = ref<HTMLElement | null>(null)

const selectedHistoryKeys = ref<string[]>([])
const historyList = ref<SessionItem[]>([])

watch(interruptModalVisible, (visible) => {
  if (visible && restorableInput.value) {
    inputValue.value = restorableInput.value
    restorableInput.value = ''
  }
})

function isActiveThread(threadId: string): boolean {
  return Boolean(threadId) && threadId === currentSessionId.value
}

function openApprovalModal(threadId: string): void {
  if (!isActiveThread(threadId)) return  // 会话已切换：旧会话的审批信号直接丢弃
  approvalThreadId.value = threadId
  isWaitingForApproval.value = true
  interruptModalVisible.value = true
  loading.value = true
}

const md = new MarkdownIt({
  html: false,
  linkify: true,
  breaks: true,
  highlight(code: string, lang: string): string {
    if (lang && hljs.getLanguage(lang)) {
      try {
        return hljs.highlight(code, { language: lang }).value
      } catch {
        // 高亮失败时回退到普通代码块
      }
    }
    return md.utils.escapeHtml(code)
  },
})

function renderMarkdown(content: string): string {
  if (!content) return ''
  return md.render(content)
}

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms))
}

async function scrollToBottom(): Promise<void> {
  await nextTick()
  if (scrollContainer.value) {
    scrollContainer.value.scrollTop = scrollContainer.value.scrollHeight
  }
}

async function requestJson<T>(url: string, options?: RequestInit): Promise<T> {
  const response = await fetch(url, options)
  if (!response.ok) {
    const detail = await response.text()
    throw new Error(`请求失败：${response.status} ${detail}`)
  }
  return (await response.json()) as T
}

async function fetchErrorDetail(response: Response): Promise<string> {
  try {
    const data = (await response.json()) as { error?: string; detail?: string }
    return data.error || data.detail || response.statusText || '请求失败'
  } catch {
    return (await response.text()) || response.statusText || '请求失败'
  }
}

function removeLastFailedAiMessage(): void {
  const last = messages.value[messages.value.length - 1]
  if (
    last?.role === 'ai' &&
    (last.status === '请求失败' || last.content.includes('请求失败'))
  ) {
    messages.value.pop()
  }
}

async function handleApprovalConflict(response: Response, threadId: string): Promise<void> {
  await fetchErrorDetail(response)
  if (!isActiveThread(threadId)) return  // 防止旧会话的 409 弹到当前会话
  removeLastFailedAiMessage()
  openApprovalModal(threadId)
  message.warning('请先处理该会话的审批弹窗')
}

async function sessionHasPendingApproval(sessionId: string): Promise<boolean> {
  try {
    const data = await requestJson<BackendMessage[]>(
      `${API_BASE}/api/sessions/${encodeURIComponent(sessionId)}/messages`,
    )
    const last = data[data.length - 1]
    return Boolean(last && last.role === 'ai' && last.content.includes('等待人工审批'))
  } catch (error: unknown) {
    console.error('检查会话审批状态失败：', error)
    return false
  }
}

async function fetchSessions(): Promise<void> {
  historyLoading.value = true
  try {
    historyList.value = await requestJson<SessionItem[]>(`${API_BASE}/api/sessions`)
    if (historyList.value.length === 0) {
      currentSessionId.value = ''
      selectedHistoryKeys.value = []
      messages.value = []
    }
  } catch (error: unknown) {
    console.error('加载会话列表失败：', error)
    historyList.value = []
    currentSessionId.value = ''
    selectedHistoryKeys.value = []
    messages.value = []
  } finally {
    historyLoading.value = false
  }
}

async function createRemoteSession(title: string): Promise<SessionItem> {
  return requestJson<SessionItem>(`${API_BASE}/api/sessions`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ title }),
  })
}

async function ensureCurrentSession(): Promise<void> {
  if (currentSessionId.value) return
  const title = inputValue.value.trim().slice(0, 15) || '新对话'
  const session = await createRemoteSession(title)
  currentSessionId.value = session.id
  selectedHistoryKeys.value = [session.id]
  historyList.value.unshift(session)
}

async function createNewChat(): Promise<void> {
  historyLoading.value = true
  try {
    const session = await createRemoteSession('新对话')
    currentSessionId.value = session.id
    selectedHistoryKeys.value = [session.id]
    historyList.value.unshift(session)
    messages.value = []
    inputValue.value = ''
    restorableInput.value = ''
    approvalThreadId.value = ''
    interruptModalVisible.value = false
    isWaitingForApproval.value = false
    loading.value = false
    await scrollToBottom()
  } catch (error: unknown) {
    console.error('新建会话失败：', error)
  } finally {
    historyLoading.value = false
  }
}

async function handleHistoryClick(info: { key: string | number }): Promise<void> {
  const sessionId = String(info.key)
  currentSessionId.value = sessionId
  selectedHistoryKeys.value = [sessionId]
  restorableInput.value = ''
  approvalThreadId.value = ''
  interruptModalVisible.value = false
  isWaitingForApproval.value = false
  loading.value = false

  try {
    const data = await requestJson<BackendMessage[]>(
      `${API_BASE}/api/sessions/${encodeURIComponent(sessionId)}/messages`,
    )
    messages.value = data

    const last = messages.value[messages.value.length - 1]
    const pending = last?.role === 'ai' && last.content.includes('等待人工审批')
    if (pending) openApprovalModal(sessionId)  // 弹窗绑定到当前点击的会话

    await scrollToBottom()
  } catch (error: unknown) {
    console.error('加载会话消息失败：', error)
  }
}

async function deleteSession(id: string): Promise<void> {
  try {
    const response = await fetch(`${API_BASE}/api/sessions/${encodeURIComponent(id)}`, {
      method: 'DELETE',
    })
    if (!response.ok) {
      throw new Error(`删除失败：${response.status}`)
    }
    if (currentSessionId.value === id) {
      currentSessionId.value = ''
      selectedHistoryKeys.value = []
      messages.value = []
      approvalThreadId.value = ''
      interruptModalVisible.value = false
      isWaitingForApproval.value = false
      loading.value = false
    }
    await fetchSessions()
  } catch (error: unknown) {
    console.error('删除会话失败：', error)
  }
}

function appendUserMessage(content: string): void {
  messages.value.push({ role: 'user', content })
}

function appendAiMessage(status = '思考中...'): ChatMessage {
  messages.value.push({ role: 'ai', content: '', status })
  return messages.value[messages.value.length - 1] as ChatMessage
}

function currentAiMessage(): ChatMessage | undefined {
  const last = messages.value[messages.value.length - 1]
  return last?.role === 'ai' ? last : undefined
}

function parseFrame(frame: string): StreamEvent | null {
  const dataLines = frame
    .split('\n')
    .filter((line) => line.startsWith('data:'))
    .map((line) => line.replace(/^data:\s?/, ''))

  if (dataLines.length === 0) return null

  try {
    return JSON.parse(dataLines.join('\n')) as StreamEvent
  } catch {
    return null
  }
}

function isBenignStreamCloseError(error: unknown): boolean {
  const detail = error instanceof Error ? error.message : String(error)
  const lowerDetail = detail.toLowerCase()
  const errorName = (error as { name?: string } | null)?.name ?? ''

  return (
    lowerDetail.includes('network error') ||
    lowerDetail.includes('aborted') ||
    lowerDetail.includes('failed to fetch') ||
    lowerDetail.includes('err_incomplete') ||
    lowerDetail.includes('incomplete chunked') ||
    errorName.toLowerCase() === 'aborterror'
  )
}

async function typeText(message: ChatMessage, text: string): Promise<void> {
  for (const char of text) {
    message.content += char
    await scrollToBottom()
    await sleep(10)
  }
}

async function handleStreamEvent(event: StreamEvent, threadId: string): Promise<void> {
  if (!isActiveThread(threadId)) return  // 会话已切换：丢弃旧流事件
  const ai = currentAiMessage() ?? appendAiMessage()

  if (event.type === 'tool_call') {
    const names = ai.toolName ? ai.toolName.split('、') : []
    if (!names.includes(event.name)) names.push(event.name)
    ai.toolName = names.join('、')
    ai.status = '正在调用工具'
    await scrollToBottom()
    return
  }

  if (event.type === 'tool_result') {
    ai.status = '工具执行完成'
    await scrollToBottom()
    return
  }

  if (event.type === 'text') {
    ai.toolName = undefined
    ai.status = undefined
    await typeText(ai, event.content)
    loading.value = false
    return
  }

  if (event.type === 'interrupt') {
    ai.status = '等待人工审批'
    ai.content = '等待人工审批'
    openApprovalModal(threadId)  // 只弹当前会话的审批弹窗
    await scrollToBottom()
  }
}

async function consumeSSE(response: Response, threadId: string): Promise<void> {
  if (!response.ok) {
    if (response.status === 409) {
      await handleApprovalConflict(response, threadId)
      return
    }
    const detail = await fetchErrorDetail(response)
    throw new Error(`请求失败：${response.status} ${detail}`)
  }
  if (!response.body) {
    throw new Error('响应体为空，无法读取 SSE 流')
  }

  const reader = response.body.getReader()
  const decoder = new TextDecoder('utf-8')
  let buffer = ''
  let finished = false

  try {
    while (!finished) {
      const { done, value } = await reader.read()
      if (done) break

      buffer += decoder.decode(value, { stream: true }).replace(/\r\n/g, '\n')

      let separatorIndex = buffer.indexOf('\n\n')
      while (separatorIndex >= 0) {
        const frame = buffer.slice(0, separatorIndex)
        buffer = buffer.slice(separatorIndex + 2)

        const event = parseFrame(frame)
        if (event) {
          if (event.type === 'end') {
            finished = true
            await reader.cancel()
            break
          }
          await handleStreamEvent(event, threadId)
        }

        separatorIndex = buffer.indexOf('\n\n')
      }
    }

    if (!finished) {
      buffer += decoder.decode().replace(/\r\n/g, '\n')
      const lastEvent = parseFrame(buffer)
      if (lastEvent && lastEvent.type !== 'end') {
        await handleStreamEvent(lastEvent, threadId)
      }
    }
  } catch (error: unknown) {
    const ai = currentAiMessage()
    if (isBenignStreamCloseError(error) && ai?.content.trim()) {
      return
    }
    throw error
  }
}

async function sendMessage(): Promise<void> {
  const query = inputValue.value.trim()

  if (isWaitingForApproval.value) {
    if (isActiveThread(approvalThreadId.value)) {
      interruptModalVisible.value = true
      message.warning('请先处理该会话的审批弹窗')
    } else {
      isWaitingForApproval.value = false
      approvalThreadId.value = ''
    }
    return
  }
  if (!query || loading.value) return

  try {
    await ensureCurrentSession()
  } catch (error: unknown) {
    const ai = appendAiMessage('会话创建失败')
    await typeText(ai, `无法创建会话：${error instanceof Error ? error.message : String(error)}`)
    return
  }

  const threadIdAtSend = currentSessionId.value  // 本次请求锁定的会话，后续异步只认它

  // 发送前兜底：以数据库真实消息为准，避免本地状态漏判导致无意义的 409
  if (await sessionHasPendingApproval(threadIdAtSend)) {
    if (!isActiveThread(threadIdAtSend)) return
    openApprovalModal(threadIdAtSend)
    message.warning('请先处理该会话的审批弹窗')
    return
  }
  if (!isActiveThread(threadIdAtSend)) return

  restorableInput.value = query
  inputValue.value = ''
  loading.value = true
  interruptModalVisible.value = false
  approvalThreadId.value = ''

  try {
    const response = await fetch(`${API_BASE}/api/chat`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        query,
        thread_id: threadIdAtSend,  // 只发本次锁定的 thread_id
      }),
    })

    if (!isActiveThread(threadIdAtSend)) return  // 请求期间切了会话，丢弃旧响应

    if (response.status === 409) {
      await handleApprovalConflict(response, threadIdAtSend)
      return
    }

    appendUserMessage(query)
    appendAiMessage()
    await scrollToBottom()

    await consumeSSE(response, threadIdAtSend)
  } catch (error: unknown) {
    if (!isActiveThread(threadIdAtSend)) return
    const detail = error instanceof Error ? error.message : String(error)
    const ai = currentAiMessage()
    const alreadyHasAnswer = Boolean(ai?.content.trim())

    // 数据已完整但连接在收尾阶段断开（network error / aborted / Failed to fetch）：静默忽略
    if (alreadyHasAnswer && isBenignStreamCloseError(error)) {
      loading.value = false
      return
    }

    const failedAi = ai ?? appendAiMessage()
    failedAi.status = '请求失败'
    await typeText(failedAi, `\n\n> 请求失败：${detail}`)
  } finally {
    if (isActiveThread(threadIdAtSend)) {
      if (!isWaitingForApproval.value && !interruptModalVisible.value) {
        loading.value = false
      }
      if (!interruptModalVisible.value) {
        restorableInput.value = ''
      }
      await scrollToBottom()
    }
  }
}

async function approve(approved: boolean): Promise<void> {
  const threadId = approvalThreadId.value
  if (!threadId || !isActiveThread(threadId)) {
    isWaitingForApproval.value = false
    interruptModalVisible.value = false
    approvalThreadId.value = ''
    loading.value = false
    message.warning('审批会话已切换，请重新选择会话')
    return
  }

  interruptModalVisible.value = false
  loading.value = true

  try {
    const response = await fetch(`${API_BASE}/api/approve`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        thread_id: threadId,  // 审批的必须是弹窗绑定的会话
        approved,
      }),
    })

    if (!isActiveThread(threadId)) return  // 审批期间切了会话，丢弃旧响应

    if (!response.ok) {
      const detail = await fetchErrorDetail(response)
      throw new Error(detail)
    }

    if (!approved) {
      const data = (await response.json()) as { content?: string }
      const ai = currentAiMessage() ?? appendAiMessage()
      ai.status = '已拒绝'
      await typeText(ai, data.content ?? '已拒绝操作')
      return
    }

    await consumeSSE(response, threadId)
  } catch (error: unknown) {
    if (!isActiveThread(threadId)) return
    const ai = currentAiMessage() ?? appendAiMessage()
    if (isBenignStreamCloseError(error) && ai.content.trim()) {
      return
    }
    ai.status = '审批请求失败'
    const detail = error instanceof Error ? error.message : String(error)
    await typeText(ai, `\n\n> 审批请求失败：${detail}`)
  } finally {
    if (isActiveThread(threadId)) {
      isWaitingForApproval.value = false
      interruptModalVisible.value = false
      approvalThreadId.value = ''
      loading.value = false
      await scrollToBottom()
    }
  }
}

onMounted(() => {
  void fetchSessions()
})
</script>

<template>
  <a-layout class="app-layout">
    <a-layout-sider width="250" theme="light" class="app-sider">
      <div class="sider-header">
        <a-button
          type="primary"
          block
          class="new-chat-button"
          :loading="historyLoading"
          @click="createNewChat"
        >
          <template #icon>
            <PlusOutlined />
          </template>
          新建对话
        </a-button>
      </div>

      <a-menu
        v-model:selectedKeys="selectedHistoryKeys"
        mode="inline"
        class="history-menu"
        @click="handleHistoryClick"
      >
        <a-menu-item v-for="item in historyList" :key="item.id">
          <div class="history-item">
            <span class="history-title" :title="item.title">{{ item.title }}</span>
            <a-button
              type="text"
              size="small"
              class="history-delete"
              @click.stop="deleteSession(item.id)"
            >
              <template #icon>
                <DeleteOutlined />
              </template>
            </a-button>
          </div>
        </a-menu-item>
      </a-menu>
    </a-layout-sider>

    <a-layout class="main-layout">
      <a-layout-header class="app-header">
        <div class="title">weekend-agent · RAG 助手</div>
        <a-tag v-if="currentSessionId" color="geekblue">会话 {{ currentSessionId }}</a-tag>
      </a-layout-header>

      <a-layout-content class="app-content">
        <div ref="scrollContainer" class="message-scroll">
          <div v-if="messages.length === 0" class="empty-hint">
            输入问题开始对话，例如：生产环境的订单服务负责人是谁？
          </div>

          <div
            v-for="(message, index) in messages"
            :key="index"
            class="message-row"
            :class="message.role"
          >
            <template v-if="message.role === 'ai'">
              <a-tag v-if="message.toolName" color="blue" class="tool-tag">
                正在调用：{{ message.toolName }}
              </a-tag>
              <a-tag v-else-if="message.status" color="orange" class="tool-tag">
                {{ message.status }}
              </a-tag>
              <div class="bubble ai-bubble" v-html="renderMarkdown(message.content)" />
            </template>

            <div v-else class="bubble user-bubble">{{ message.content }}</div>
          </div>
        </div>
      </a-layout-content>

      <a-layout-footer class="app-footer">
        <div class="input-row">
          <a-input
            v-model:value="inputValue"
            class="chat-input"
            :disabled="loading || isWaitingForApproval"
            :placeholder="isWaitingForApproval ? '请先处理该会话的审批弹窗' : '请输入问题，按 Enter 发送'"
            @press-enter="sendMessage"
          />
          <a-button
            type="primary"
            :loading="loading"
            :disabled="isWaitingForApproval"
            @click="sendMessage"
          >发送</a-button>
        </div>
        <div class="input-hint">Enter 发送 · 支持 Markdown 与代码高亮</div>
      </a-layout-footer>
    </a-layout>
  </a-layout>

  <a-modal
    v-model:open="interruptModalVisible"
    title="高危操作审批"
    :closable="false"
    :mask="true"
    :mask-closable="false"
    :mask-style="{ backgroundColor: 'rgba(0, 0, 0, 0.65)' }"
    :footer="null"
  >
    <p>检测到高危操作，是否批准？</p>
    <p class="modal-hint">同意后将执行高危工具；拒绝则终止本次操作。</p>

    <div class="modal-footer">
      <a-button @click="approve(false)">拒绝</a-button>
      <a-button danger @click="approve(false)">强制终止挂起</a-button>
      <a-button type="primary" @click="approve(true)">同意</a-button>
    </div>
  </a-modal>
</template>

<style scoped>
.app-layout {
  height: 100vh;
  background: #f5f7fb;
}

.app-sider {
  background: #fff;
  border-right: 1px solid #e5e7eb;
}

.sider-header {
  padding: 16px;
  border-bottom: 1px solid #f0f0f0;
}

.new-chat-button {
  height: 40px;
}

.history-menu {
  height: calc(100vh - 73px);
  overflow-y: auto;
  background: #fff;
  border-right: 0;
}

.history-menu :deep(.ant-menu-item) {
  width: calc(100% - 16px);
  height: 44px;
  margin: 4px 8px;
  padding: 0 8px 0 12px !important;
  border-radius: 8px;
  line-height: 44px;
}

.history-menu :deep(.ant-menu-item-selected) {
  color: #1677ff !important;
  background: #e6f4ff !important;
}

.history-item {
  display: flex;
  align-items: center;
  justify-content: space-between;
  width: 100%;
  gap: 8px;
}

.history-title {
  flex: 1;
  min-width: 0;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.history-delete {
  flex: 0 0 auto;
  color: #94a3b8;
}

.history-delete:hover {
  color: #ff4d4f !important;
}

.main-layout {
  flex: 1;
  min-width: 0;
  height: 100vh;
  background: #f5f7fb;
}

.app-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  height: 56px;
  padding: 0 24px;
  background: #001529;
  color: #fff;
}

.title {
  font-size: 16px;
  font-weight: 600;
}

.app-content {
  flex: 1;
  min-height: 0;
  padding: 16px 24px;
  overflow: hidden;
}

.message-scroll {
  height: 100%;
  overflow-y: auto;
  padding-right: 8px;
}

.empty-hint {
  margin-top: 80px;
  text-align: center;
  color: #94a3b8;
}

.message-row {
  display: flex;
  flex-direction: column;
  margin-bottom: 16px;
}

.message-row.user {
  align-items: flex-end;
}

.message-row.ai {
  align-items: flex-start;
}

.bubble {
  max-width: 72%;
  padding: 10px 14px;
  border-radius: 12px;
  line-height: 1.65;
  word-break: break-word;
}

.user-bubble {
  background: #1677ff;
  color: #fff;
  border-bottom-right-radius: 2px;
}

.ai-bubble {
  background: #fff;
  color: #1f2937;
  border-bottom-left-radius: 2px;
  box-shadow: 0 2px 8px rgba(15, 23, 42, 0.08);
}

.tool-tag {
  align-self: flex-start;
  margin-bottom: 6px;
}

.app-footer {
  padding: 12px 24px 16px;
  background: #fff;
  border-top: 1px solid #e5e7eb;
}

.input-row {
  display: flex;
  gap: 12px;
}

.chat-input.ant-input {
  border: 2px solid #1677ff !important;
  border-radius: 8px !important;
  box-shadow: 0 0 0 3px rgba(22, 119, 255, 0.12) !important;
}

.chat-input.ant-input:focus,
.chat-input.ant-input-focused {
  border-color: #1677ff !important;
  box-shadow: 0 0 0 3px rgba(22, 119, 255, 0.2) !important;
}

.input-hint {
  margin-top: 6px;
  font-size: 12px;
  color: #94a3b8;
}

.modal-hint {
  color: #64748b;
  font-size: 13px;
}

.modal-footer {
  display: flex;
  justify-content: flex-end;
  gap: 8px;
  margin-top: 20px;
}

.ai-bubble :deep(p) {
  margin: 0 0 8px;
}

.ai-bubble :deep(p:last-child) {
  margin-bottom: 0;
}

.ai-bubble :deep(pre) {
  margin: 8px 0;
  padding: 10px 12px;
  border-radius: 8px;
  background: #0d1117;
  color: #c9d1d9;
  overflow-x: auto;
}

.ai-bubble :deep(code) {
  font-family: 'SFMono-Regular', Consolas, 'Liberation Mono', Menlo, monospace;
}
</style>

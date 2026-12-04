import express from 'express';
import path from 'path';
import fs from 'fs/promises';
import fsSync from 'fs';
import http from 'http';
import { WebSocketServer, WebSocket } from 'ws';
import { fileURLToPath } from 'url';
import { createRequire } from 'module';
import crypto from 'crypto';
import dotenv from 'dotenv';
import type * as WebPushModule from 'web-push';
import { GoogleGenAI, ThinkingLevel, Modality, Type, type LiveServerMessage } from '@google/genai';
import { adminAuth } from './src/lib/firebase-admin.ts';

const require = createRequire(import.meta.url);
const webpush = require('web-push') as typeof WebPushModule;

dotenv.config();

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const app = express();
const PORT =
  process.env.NODE_ENV === 'production'
    ? Number(process.env.PORT) || 3000
    : 3000;

// Body parser with 100MB limit to allow large books and image dataURLs without payload limits
app.use(express.json({ limit: '100mb' }));
app.use(express.urlencoded({ extended: true, limit: '100mb' }));
app.use('/pdfjs', express.static(path.join(__dirname, 'node_modules/pdfjs-dist')));
app.use('/pdfjs', (_req, res) => res.status(404).end());

app.get('/api/health', (_req, res) => {
  res.json({ status: 'ok', timestamp: new Date().toISOString() });
});

// Lazy-initialize GoogleGenAI SDK
let aiClient: GoogleGenAI | null = null;
function getAiClient(): GoogleGenAI {
  if (!aiClient) {
    aiClient = new GoogleGenAI({
      apiKey: process.env.GEMINI_API_KEY,
      httpOptions: {
        headers: {
          'User-Agent': 'aistudio-build',
        },
      },
    });
  }
  return aiClient;
}

let ttsAiClient: GoogleGenAI | null = null;
function getTtsAiClient(): GoogleGenAI {
  if (!ttsAiClient) {
    ttsAiClient = new GoogleGenAI({
      apiKey: process.env.GEMINI_API_KEY,
      apiVersion: 'v1beta',
      httpOptions: {
        headers: {
          'User-Agent': 'aistudio-build',
        },
      },
    });
  }
  return ttsAiClient;
}

function getAiErrorStatus(error: any): number {
  const numeric = Number(error?.status ?? error?.code);
  if (Number.isFinite(numeric) && numeric >= 400 && numeric < 600) {
    return numeric;
  }
  const msg = String(error?.message || error || '');
  if (msg.includes('"code":503') || msg.includes('UNAVAILABLE') || msg.toLowerCase().includes('high demand')) {
    return 503;
  }
  if (msg.includes('"code":429') || msg.includes('RESOURCE_EXHAUSTED')) {
    return 429;
  }
  if (msg.includes('"code":500') || msg.includes('INTERNAL')) {
    return 500;
  }
  if (msg.includes('"code":400') || msg.includes('INVALID_ARGUMENT')) {
    return 400;
  }
  if (msg.includes('"code":401') || msg.includes('"code":403') || msg.includes('PERMISSION_DENIED')) {
    return 403;
  }
  return 500;
}

function isTransientAiError(error: any): boolean {
  const status = getAiErrorStatus(error);
  if (status === 503 || status === 429 || status === 500 || status === 502 || status === 504) {
    return true;
  }
  const msg = String(error?.message || '').toLowerCase();
  return (
    msg.includes('unavailable') ||
    msg.includes('high demand') ||
    msg.includes('overloaded') ||
    msg.includes('temporarily') ||
    msg.includes('rate limit') ||
    msg.includes('econnreset') ||
    msg.includes('etimedout') ||
    msg.includes('fetch failed')
  );
}

async function sleepWithJitter(baseMs: number): Promise<void> {
  const jitter = Math.floor(Math.random() * 250);
  await new Promise((resolve) => setTimeout(resolve, baseMs + jitter));
}

async function generateContentWithResilience(params: {
  contents: any;
  systemInstruction: string;
  responseMimeType?: string;
  responseSchema?: any;
}): Promise<any> {
  const client = getAiClient();
  const attempts: Array<{ model: string; useThinking: boolean; delayBeforeMs: number }> = [
    { model: 'gemini-4-hydrogen', useThinking: true, delayBeforeMs: 0 },
    { model: 'gemini-4-hydrogen', useThinking: true, delayBeforeMs: 750 },
    { model: 'gemini-3.1-flash-lite', useThinking: false, delayBeforeMs: 500 },
    { model: 'gemini-3.1-flash-lite', useThinking: false, delayBeforeMs: 1200 },
  ];

  let lastError: any = null;
  for (let i = 0; i < attempts.length; i++) {
    const step = attempts[i];
    if (step.delayBeforeMs > 0) {
      await sleepWithJitter(step.delayBeforeMs);
    }
    try {
      const config: any = {
        systemInstruction: params.systemInstruction,
      };
      if (params.responseMimeType) {
        config.responseMimeType = params.responseMimeType;
      }
      if (params.responseSchema) {
        config.responseSchema = params.responseSchema;
      }
      if (step.useThinking) {
        config.thinkingConfig = { thinkingLevel: ThinkingLevel.LOW };
      }
      return await client.models.generateContent({
        model: step.model,
        contents: params.contents,
        config,
      });
    } catch (err: any) {
      lastError = err;
      if (!isTransientAiError(err)) {
        throw err;
      }
      console.warn(
        `AI attempt ${i + 1}/${attempts.length} (${step.model}) transient issue (${getAiErrorStatus(err)}): retrying...`
      );
    }
  }

  throw lastError;
}
import { requireAuth, AuthRequest } from './src/middleware/auth.ts';
import { getOrCreateUser, getCloudDocuments, saveCloudDocument, deleteCloudDocument } from './src/db/users.ts';

// PostgreSQL + Firebase Database Sync endpoints
// 1. Sync User to server directory and Cloud SQL PostgreSQL (when configured)
app.post('/api/sync-user', requireAuth, async (req: AuthRequest, res) => {
  try {
    const user = req.user!;
    const { displayName, photoURL, role, grade } = req.body || {};
    const state = await loadPublicState();
    upsertServerUser(state, {
      uid: user.uid,
      email: user.email || '',
      name: String(displayName || user.name || (user.email ? user.email.split('@')[0] : '') || 'طالب متميز').slice(0, 100),
      photoURL: typeof photoURL === 'string' ? photoURL.slice(0, 195000) : (user.picture || ''),
      role: typeof role === 'string' ? role.slice(0, 30) : undefined,
      grade: typeof grade === 'string' ? grade.slice(0, 80) : undefined,
    });
    await persistPublicState();

    if (!process.env.SQL_HOST) {
      return res.json({ success: true, skipped: true });
    }
    const syncedUser = await getOrCreateUser(
      user.uid,
      user.email || '',
      displayName || user.name || 'طالب متميز',
      photoURL || user.picture || ''
    );
    return res.json({ success: true, user: syncedUser });
  } catch (error: any) {
    console.error('User sync error in PostgreSQL:', error);
    return res.status(500).json({ error: 'Failed to sync user to database', details: error?.message });
  }
});

// 2. Fetch Documents from PostgreSQL
app.get('/api/documents', async (_req, res) => {
  try {
    if (!process.env.SQL_HOST) {
      return res.json({ success: true, documents: [] });
    }
    const docs = await getCloudDocuments();
    return res.json({ success: true, documents: docs });
  } catch (error: any) {
    console.error('Fetch documents error:', error);
    return res.status(500).json({ error: 'Failed to fetch documents', details: error?.message });
  }
});

// 3. Save Document to PostgreSQL (authenticated)
app.post('/api/documents', requireAuth, async (req: AuthRequest, res) => {
  try {
    if (!process.env.SQL_HOST) {
      return res.json({ success: true, skipped: true });
    }
    const user = req.user!;
    const docData = req.body;
    if (!docData || typeof docData.id !== 'string' || !docData.id.trim() || typeof docData.title !== 'string' || !docData.title.trim()) {
      return res.status(400).json({ error: 'Invalid document payload' });
    }
    const saved = await saveCloudDocument({
      ...docData,
      userId: user.uid,
    });
    return res.json({ success: true, document: saved });
  } catch (error: any) {
    console.error('Save document error in PostgreSQL:', error);
    return res.status(500).json({ error: 'Failed to save document', details: error?.message });
  }
});

// 4. Delete Document from PostgreSQL (authenticated)
app.delete('/api/documents/:id', requireAuth, async (req: AuthRequest, res) => {
  try {
    if (!process.env.SQL_HOST) {
      return res.json({ success: true, skipped: true });
    }
    const { id } = req.params;
    if (!id) {
      return res.status(400).json({ error: 'Document id is required' });
    }
    await deleteCloudDocument(id, req.user!.uid);
    return res.json({ success: true });
  } catch (error: any) {
    console.error('Delete document error in PostgreSQL:', error);
    return res.status(500).json({ error: 'Failed to delete document', details: error?.message });
  }
});

// 5. Videos Endpoints
app.get('/api/videos', async (_req, res) => {
  try {
    if (!process.env.SQL_HOST) {
      return res.json({ success: true, videos: [] });
    }
    const { db } = await import('./src/db/index.ts');
    const { videos } = await import('./src/db/schema.ts');
    const { desc } = await import('drizzle-orm');
    const rows = await db.select().from(videos).orderBy(desc(videos.createdAt));
    return res.json({ success: true, videos: rows });
  } catch (err: any) {
    console.warn('PostgreSQL videos fetch note:', err?.message);
    return res.json({ success: true, videos: [] });
  }
});

app.post('/api/videos', requireAuth, async (req: AuthRequest, res) => {
  try {
    if (!process.env.SQL_HOST) {
      return res.json({ success: true, skipped: true });
    }
    const { id, title, description, type, durationSeconds, videoUrl, thumbnailUrl, subject, grade, author, likesCount } = req.body || {};
    if (!id || typeof id !== 'string') {
      return res.status(400).json({ error: 'Video id is required' });
    }
    const { db } = await import('./src/db/index.ts');
    const { videos } = await import('./src/db/schema.ts');
    const safeDuration = Math.max(1, Math.round(Number(durationSeconds) || 60));
    const safeLikes = Math.max(0, Math.round(Number(likesCount) || 0));
    const safeType = type === 'lesson' ? 'lesson' : 'shorts';
    await db.insert(videos).values({
      id,
      userId: req.user!.uid,
      author: author || 'ناشر',
      title: title || 'فيديو تعليمي',
      description: description || '',
      type: safeType,
      durationSeconds: safeDuration,
      videoUrl: videoUrl || '',
      thumbnailUrl: thumbnailUrl || '',
      subject: subject || 'arabic',
      grade: grade || 'الصف الخامس الابتدائي',
      likesCount: safeLikes,
    }).onConflictDoUpdate({
      target: videos.id,
      set: {
        title: title || 'فيديو تعليمي',
        description: description || '',
        type: safeType,
        durationSeconds: safeDuration,
        videoUrl: videoUrl || '',
        thumbnailUrl: thumbnailUrl || '',
        subject: subject || 'arabic',
        grade: grade || 'الصف الخامس الابتدائي',
        likesCount: safeLikes,
        updatedAt: new Date(),
      },
    });
    return res.json({ success: true });
  } catch (err: any) {
    console.warn('PostgreSQL video save error note:', err?.message);
    return res.status(500).json({ error: 'Failed to save video to database' });
  }
});

app.delete('/api/videos/:id', requireAuth, async (req: AuthRequest, res) => {
  try {
    if (!process.env.SQL_HOST) {
      return res.json({ success: true, skipped: true });
    }
    const { id } = req.params;
    if (!id) {
      return res.status(400).json({ error: 'Video id is required' });
    }
    const { db } = await import('./src/db/index.ts');
    const { videos } = await import('./src/db/schema.ts');
    const { and, eq } = await import('drizzle-orm');
    await db.delete(videos).where(and(eq(videos.id, id), eq(videos.userId, req.user!.uid)));
    return res.json({ success: true });
  } catch (err: any) {
    console.warn('PostgreSQL video delete error note:', err?.message);
    return res.status(500).json({ error: 'Failed to delete video from database' });
  }
});

// 6. Quizzes Endpoints
app.get('/api/quizzes', async (_req, res) => {
  try {
    if (!process.env.SQL_HOST) {
      return res.json({ success: true, skipped: true, quizzes: [] });
    }
    const { db } = await import('./src/db/index.ts');
    const { quizzes } = await import('./src/db/schema.ts');
    const { desc } = await import('drizzle-orm');
    const rows = await db.select().from(quizzes).orderBy(desc(quizzes.createdAt));
    const normalized = rows.map((r: any) => {
      let questions: any[] = [];
      try {
        const parsed = JSON.parse(r.questionsJson || '[]');
        if (Array.isArray(parsed)) questions = parsed;
      } catch {
        questions = [];
      }
      return {
        id: r.id,
        userId: r.userId || undefined,
        author: r.author || 'معلم',
        title: r.title || 'اختبار تفاعلي',
        grade: r.grade || 'الصف الخامس الابتدائي',
        durationMode: r.durationMode === 'temporary' ? 'temporary' : 'always',
        expireDate: r.expireDate || undefined,
        totalQuestions: Math.max(1, Number(r.totalQuestions) || questions.length || 1),
        questions,
        subject: r.subject || 'arabic',
        attemptsCount: Math.max(0, Number(r.attemptsCount) || 0),
        createdAt: r.createdAt instanceof Date ? r.createdAt.toISOString() : String(r.createdAt || new Date().toISOString()),
      };
    });
    return res.json({ success: true, quizzes: normalized });
  } catch (err: any) {
    console.warn('PostgreSQL quizzes fetch error note:', err?.message);
    return res.json({ success: true, quizzes: [] });
  }
});

app.post('/api/quizzes', requireAuth, async (req: AuthRequest, res) => {
  try {
    if (!process.env.SQL_HOST) {
      return res.json({ success: true, skipped: true });
    }
    const { id, author, title, grade, durationMode, expireDate, totalQuestions, questionsJson, subject, attemptsCount } = req.body || {};
    if (!id || typeof id !== 'string') {
      return res.status(400).json({ error: 'Quiz id is required' });
    }
    const { db } = await import('./src/db/index.ts');
    const { quizzes } = await import('./src/db/schema.ts');
    const safeTotal = Math.max(1, Math.round(Number(totalQuestions) || 5));
    const safeAttempts = Math.max(0, Math.round(Number(attemptsCount) || 0));
    await db.insert(quizzes).values({
      id,
      userId: req.user!.uid,
      author: author || 'معلم',
      title: title || 'اختبار تفاعلي',
      grade: grade || 'الصف الخامس الابتدائي',
      durationMode: durationMode || 'always',
      expireDate: expireDate || null,
      totalQuestions: safeTotal,
      questionsJson: questionsJson || '[]',
      subject: subject || 'arabic',
      attemptsCount: safeAttempts,
    }).onConflictDoUpdate({
      target: quizzes.id,
      set: {
        title: title || 'اختبار تفاعلي',
        grade: grade || 'الصف الخامس الابتدائي',
        totalQuestions: safeTotal,
        questionsJson: questionsJson || '[]',
        subject: subject || 'arabic',
        attemptsCount: safeAttempts,
      },
    });
    return res.json({ success: true });
  } catch (err: any) {
    console.warn('PostgreSQL quiz save error note:', err?.message);
    return res.status(500).json({ error: 'Failed to save quiz to database' });
  }
});

app.delete('/api/quizzes/:id', requireAuth, async (req: AuthRequest, res) => {
  try {
    if (!process.env.SQL_HOST) {
      return res.json({ success: true, skipped: true });
    }
    const { id } = req.params;
    if (!id) {
      return res.status(400).json({ error: 'Quiz id is required' });
    }
    const { db } = await import('./src/db/index.ts');
    const { quizzes } = await import('./src/db/schema.ts');
    const { and, eq } = await import('drizzle-orm');
    await db.delete(quizzes).where(and(eq(quizzes.id, id), eq(quizzes.userId, req.user!.uid)));
    return res.json({ success: true });
  } catch (err: any) {
    console.warn('PostgreSQL quiz delete error note:', err?.message);
    return res.status(500).json({ error: 'Failed to delete quiz from database' });
  }
});

// 7. Comments Endpoints (PostgreSQL / Cloud SQL)
app.get('/api/comments', async (req, res) => {
  try {
    if (!process.env.SQL_HOST) {
      return res.json({ success: true, skipped: true, comments: [] });
    }
    const targetId = typeof req.query.targetId === 'string' ? req.query.targetId.trim() : '';
    const { db } = await import('./src/db/index.ts');
    const { comments } = await import('./src/db/schema.ts');
    const { desc, eq } = await import('drizzle-orm');
    const rows = targetId
      ? await db.select().from(comments).where(eq(comments.targetId, targetId)).orderBy(desc(comments.createdAt))
      : await db.select().from(comments).orderBy(desc(comments.createdAt));

    const normalized = rows.map((r: any) => ({
      id: r.id,
      targetId: r.targetId,
      targetType: r.targetType === 'document' ? 'document' : 'video',
      userId: r.userId || 'anonymous',
      userName: r.authorName || 'طالب',
      userPhotoURL: r.authorPhoto || undefined,
      role: ['student', 'teacher', 'parent'].includes(r.authorRole) ? r.authorRole : 'student',
      content: r.content || '',
      likesCount: Math.max(0, Number(r.likesCount) || 0),
      createdAt: r.createdAt instanceof Date ? r.createdAt.toISOString() : String(r.createdAt || new Date().toISOString()),
    }));
    return res.json({ success: true, comments: normalized });
  } catch (err: any) {
    console.warn('PostgreSQL comments fetch note:', err?.message);
    return res.json({ success: true, comments: [] });
  }
});

app.post('/api/comments', async (req, res) => {
  try {
    if (!process.env.SQL_HOST) {
      return res.json({ success: true, skipped: true });
    }
    const { id, targetId, targetType, userId, authorName, authorPhoto, authorRole, content, reaction, likesCount } = req.body || {};
    if (!id || !targetId) {
      return res.status(400).json({ error: 'Comment id and targetId are required' });
    }
    const { db } = await import('./src/db/index.ts');
    const { comments } = await import('./src/db/schema.ts');
    const safeLikes = Math.max(0, Math.round(Number(likesCount) || 0));
    await db.insert(comments).values({
      id,
      targetId,
      targetType: targetType || 'video',
      userId: userId || 'anonymous',
      authorName: authorName || 'مستخدم',
      authorPhoto: authorPhoto || null,
      authorRole: authorRole || 'student',
      content: content || '',
      reaction: reaction || null,
      likesCount: safeLikes,
    }).onConflictDoUpdate({
      target: comments.id,
      set: {
        content: content || '',
        reaction: reaction || null,
        likesCount: safeLikes,
      },
    });
    return res.json({ success: true });
  } catch (err: any) {
    console.warn('PostgreSQL comment save error note:', err?.message);
    return res.status(500).json({ error: 'Failed to save comment to database' });
  }
});

app.delete('/api/comments/:id', async (req, res) => {
  try {
    if (!process.env.SQL_HOST) {
      return res.json({ success: true, skipped: true });
    }
    const { id } = req.params;
    if (!id) {
      return res.status(400).json({ error: 'Comment id is required' });
    }
    const { db } = await import('./src/db/index.ts');
    const { comments } = await import('./src/db/schema.ts');
    const { eq } = await import('drizzle-orm');
    await db.delete(comments).where(eq(comments.id, id));
    return res.json({ success: true });
  } catch (err: any) {
    console.warn('PostgreSQL comment delete error note:', err?.message);
    return res.status(500).json({ error: 'Failed to delete comment from database' });
  }
});

// 8. Public Cross-Device Document, Videos, Quizzes, Comments, Reminders & Deletion Tombstones Relay (Zero login required)
const PUBLIC_DATA_ROOT = path.join(__dirname, '.qalami-data');
const PUBLIC_DOCS_DIR = path.join(PUBLIC_DATA_ROOT, 'documents');
const PUBLIC_VIDEOS_DIR = path.join(PUBLIC_DATA_ROOT, 'videos');
const PUBLIC_POSTS_DIR = path.join(PUBLIC_DATA_ROOT, 'posts');
const PUBLIC_STATE_FILE = path.join(PUBLIC_DATA_ROOT, 'state.json');
const publicDocSseClients = new Set<express.Response>();

interface ServerSiteUserRecord {
  uid: string;
  email?: string;
  name: string;
  photoURL?: string;
  role?: string;
  grade?: string;
  lastSeenAt?: string;
}

interface ServerBanRecord {
  uid?: string;
  email?: string;
  name?: string;
  bannedAt: string;
}

interface StoredPushSubscription {
  endpoint: string;
  keys: {
    p256dh: string;
    auth: string;
  };
  deviceLabel?: string;
  updatedAt: string;
}

interface ServerUserSyncState {
  likedVideoIds: string[];
  likedPostIds: string[];
  likedCommentIds: string[];
  favoriteDocIds: string[];
  subscribedPublisherKeys: string[];
  reminders: any[];
  deletedReminderIds: string[];
  studyProgress: any | null;
  updatedAt: string;
}

interface PublicRelayState {
  deletedDocuments: Record<string, number>;
  videos: Record<string, any>;
  deletedVideos: Record<string, number>;
  quizzes: Record<string, any>;
  deletedQuizzes: Record<string, number>;
  comments: Record<string, any>;
  deletedComments: Record<string, number>;
  deletedReminders: Record<string, number>;
  posts: Record<string, any>;
  deletedPosts: Record<string, number>;
  quickNotes: Record<string, any>;
  deletedQuickNotes: Record<string, number>;
  users: Record<string, ServerSiteUserRecord>;
  userStates: Record<string, ServerUserSyncState>;
  bannedUsers: Record<string, ServerBanRecord>;
  bannedEmails: Record<string, ServerBanRecord>;
  pushSubscriptions: Record<string, StoredPushSubscription[]>;
}

let cachedPublicState: PublicRelayState | null = null;
let stateWritePromise: Promise<void> = Promise.resolve();

function createEmptyUserSyncState(): ServerUserSyncState {
  return {
    likedVideoIds: [],
    likedPostIds: [],
    likedCommentIds: [],
    favoriteDocIds: [],
    subscribedPublisherKeys: [],
    reminders: [],
    deletedReminderIds: [],
    studyProgress: null,
    updatedAt: new Date().toISOString(),
  };
}

function createEmptyPublicState(): PublicRelayState {
  return {
    deletedDocuments: {},
    videos: {},
    deletedVideos: {},
    quizzes: {},
    deletedQuizzes: {},
    comments: {},
    deletedComments: {},
    deletedReminders: {},
    posts: {},
    deletedPosts: {},
    quickNotes: {},
    deletedQuickNotes: {},
    users: {},
    userStates: {},
    bannedUsers: {},
    bannedEmails: {},
    pushSubscriptions: {},
  };
}

function normalizeEmailKey(email?: unknown): string {
  return typeof email === 'string' ? email.trim().toLowerCase() : '';
}

function upsertServerUser(
  state: PublicRelayState,
  input: {
    uid: string;
    email?: string;
    name?: string;
    photoURL?: string;
    role?: string;
    grade?: string;
  }
): ServerSiteUserRecord | null {
  const uid = typeof input.uid === 'string' ? input.uid.trim().slice(0, 128) : '';
  if (
    !uid ||
    uid === 'public_publisher' ||
    uid === 'guest_user' ||
    uid === 'guest_student' ||
    uid === 'anonymous' ||
    uid.startsWith('publisher_')
  ) {
    return null;
  }
  const existing = state.users[uid];
  const normalizedEmail = normalizeEmailKey(input.email) || normalizeEmailKey(existing?.email);
  const cleanName =
    (typeof input.name === 'string' ? input.name.trim().slice(0, 100) : '') ||
    existing?.name ||
    (normalizedEmail ? normalizedEmail.split('@')[0] : 'مستخدم');
  const cleanPhoto =
    typeof input.photoURL === 'string' && !input.photoURL.startsWith('blob:') && input.photoURL.trim()
      ? input.photoURL.slice(0, 195000)
      : existing?.photoURL || '';
  const record: ServerSiteUserRecord = {
    uid,
    email: normalizedEmail || undefined,
    name: cleanName,
    photoURL: cleanPhoto || undefined,
    role: input.role || existing?.role || 'student',
    grade: input.grade || existing?.grade || 'الصف الخامس الابتدائي',
    lastSeenAt: new Date().toISOString(),
  };
  state.users[uid] = record;
  return record;
}

function getOrInitUserSyncState(state: PublicRelayState, uid: string): ServerUserSyncState {
  if (!state.userStates || typeof state.userStates !== 'object') {
    state.userStates = {};
  }
  const existing = state.userStates[uid];
  if (!existing || typeof existing !== 'object') {
    const fresh = createEmptyUserSyncState();
    state.userStates[uid] = fresh;
    return fresh;
  }
  existing.likedVideoIds = Array.isArray(existing.likedVideoIds) ? existing.likedVideoIds : [];
  existing.likedPostIds = Array.isArray(existing.likedPostIds) ? existing.likedPostIds : [];
  existing.likedCommentIds = Array.isArray(existing.likedCommentIds) ? existing.likedCommentIds : [];
  existing.favoriteDocIds = Array.isArray(existing.favoriteDocIds) ? existing.favoriteDocIds : [];
  existing.subscribedPublisherKeys = Array.isArray(existing.subscribedPublisherKeys)
    ? existing.subscribedPublisherKeys
    : [];
  existing.reminders = Array.isArray(existing.reminders) ? existing.reminders : [];
  existing.deletedReminderIds = Array.isArray(existing.deletedReminderIds) ? existing.deletedReminderIds : [];
  if (!existing.updatedAt) existing.updatedAt = new Date().toISOString();
  return existing;
}

function computeSubscriberCounts(state: PublicRelayState): Record<string, number> {
  const counts: Record<string, number> = {};
  for (const userState of Object.values(state.userStates || {})) {
    if (!userState || !Array.isArray(userState.subscribedPublisherKeys)) continue;
    const seenForUser = new Set<string>();
    for (const rawKey of userState.subscribedPublisherKeys) {
      const k = typeof rawKey === 'string' ? rawKey.trim() : '';
      if (!k || seenForUser.has(k)) continue;
      seenForUser.add(k);
      counts[k] = (counts[k] || 0) + 1;
    }
  }
  return counts;
}

function isUserOrEmailBanned(
  state: PublicRelayState,
  uid?: unknown,
  email?: unknown
): { banned: boolean; bannedAt?: string } {
  const cleanUid = typeof uid === 'string' ? uid.trim() : '';
  let cleanEmail = normalizeEmailKey(email);
  if (!cleanEmail && cleanUid && state.users?.[cleanUid]?.email) {
    cleanEmail = normalizeEmailKey(state.users[cleanUid].email);
  }
  if (cleanUid && state.bannedUsers[cleanUid]) {
    return { banned: true, bannedAt: state.bannedUsers[cleanUid].bannedAt };
  }
  if (cleanEmail && state.bannedEmails[cleanEmail]) {
    return { banned: true, bannedAt: state.bannedEmails[cleanEmail].bannedAt };
  }
  if (cleanUid) {
    for (const rec of Object.values(state.bannedEmails)) {
      if (rec?.uid && rec.uid === cleanUid) {
        return { banned: true, bannedAt: rec.bannedAt };
      }
    }
  }
  if (cleanEmail) {
    for (const rec of Object.values(state.bannedUsers)) {
      if (normalizeEmailKey(rec?.email) === cleanEmail) {
        return { banned: true, bannedAt: rec.bannedAt };
      }
    }
    for (const u of Object.values(state.users || {})) {
      if (normalizeEmailKey(u?.email) === cleanEmail && u?.uid && state.bannedUsers[u.uid]) {
        return { banned: true, bannedAt: state.bannedUsers[u.uid].bannedAt };
      }
    }
  }
  return { banned: false };
}

async function getBearerIdentity(req: express.Request): Promise<{ uid?: string; email?: string }> {
  const authHeader = req.headers.authorization || '';
  if (!authHeader.startsWith('Bearer ')) return {};
  try {
    const decoded = await adminAuth.verifyIdToken(authHeader.slice(7).trim());
    return { uid: decoded.uid, email: decoded.email || undefined };
  } catch {
    return {};
  }
}

async function loadPublicState(): Promise<PublicRelayState> {
  if (cachedPublicState) return cachedPublicState;
  await fs.mkdir(PUBLIC_DATA_ROOT, { recursive: true });
  try {
    const raw = await fs.readFile(PUBLIC_STATE_FILE, 'utf-8');
    const parsed = JSON.parse(raw);
    const empty = createEmptyPublicState();
    cachedPublicState = {
      deletedDocuments: parsed?.deletedDocuments && typeof parsed.deletedDocuments === 'object' ? parsed.deletedDocuments : empty.deletedDocuments,
      videos: parsed?.videos && typeof parsed.videos === 'object' ? parsed.videos : empty.videos,
      deletedVideos: parsed?.deletedVideos && typeof parsed.deletedVideos === 'object' ? parsed.deletedVideos : empty.deletedVideos,
      quizzes: parsed?.quizzes && typeof parsed.quizzes === 'object' ? parsed.quizzes : empty.quizzes,
      deletedQuizzes: parsed?.deletedQuizzes && typeof parsed.deletedQuizzes === 'object' ? parsed.deletedQuizzes : empty.deletedQuizzes,
      comments: parsed?.comments && typeof parsed.comments === 'object' ? parsed.comments : empty.comments,
      deletedComments: parsed?.deletedComments && typeof parsed.deletedComments === 'object' ? parsed.deletedComments : empty.deletedComments,
      deletedReminders: parsed?.deletedReminders && typeof parsed.deletedReminders === 'object' ? parsed.deletedReminders : empty.deletedReminders,
      posts: parsed?.posts && typeof parsed.posts === 'object' ? parsed.posts : empty.posts,
      deletedPosts: parsed?.deletedPosts && typeof parsed.deletedPosts === 'object' ? parsed.deletedPosts : empty.deletedPosts,
      quickNotes: parsed?.quickNotes && typeof parsed.quickNotes === 'object' ? parsed.quickNotes : empty.quickNotes,
      deletedQuickNotes: parsed?.deletedQuickNotes && typeof parsed.deletedQuickNotes === 'object' ? parsed.deletedQuickNotes : empty.deletedQuickNotes,
      users: parsed?.users && typeof parsed.users === 'object' ? parsed.users : empty.users,
      userStates: parsed?.userStates && typeof parsed.userStates === 'object' ? parsed.userStates : empty.userStates,
      bannedUsers: parsed?.bannedUsers && typeof parsed.bannedUsers === 'object' ? parsed.bannedUsers : empty.bannedUsers,
      bannedEmails: parsed?.bannedEmails && typeof parsed.bannedEmails === 'object' ? parsed.bannedEmails : empty.bannedEmails,
      pushSubscriptions: parsed?.pushSubscriptions && typeof parsed.pushSubscriptions === 'object' ? parsed.pushSubscriptions : empty.pushSubscriptions,
    };
  } catch {
    cachedPublicState = createEmptyPublicState();
  }
  return cachedPublicState;
}

async function persistPublicState(): Promise<void> {
  const snapshot = cachedPublicState;
  if (!snapshot) return;
  const serialized = JSON.stringify(snapshot);
  stateWritePromise = stateWritePromise
    .then(async () => {
      await fs.mkdir(PUBLIC_DATA_ROOT, { recursive: true });
      await fs.writeFile(PUBLIC_STATE_FILE, serialized, 'utf-8');
    })
    .catch((err) => {
      console.warn('Public state persist note:', err?.message);
    });
  return stateWritePromise;
}

function broadcastPublicDocEvent(payload: Record<string, any>) {
  const frame = `data: ${JSON.stringify(payload)}\n\n`;
  for (const client of publicDocSseClients) {
    try {
      client.write(frame);
    } catch {
      publicDocSseClients.delete(client);
    }
  }
}

function sanitizePublicDocId(rawId: unknown): string {
  if (typeof rawId !== 'string') return '';
  const cleaned = rawId.trim().replace(/[^a-zA-Z0-9_-]/g, '_').slice(0, 128);
  if (!cleaned || cleaned === '.' || cleaned === '..') return '';
  return cleaned;
}

function isDocDeletedInState(state: PublicRelayState, rawId?: string, safeId?: string): boolean {
  if (rawId && state.deletedDocuments[rawId]) return true;
  if (safeId && state.deletedDocuments[safeId]) return true;
  return false;
}

function isVideoDeletedInState(state: PublicRelayState, rawId?: string, safeId?: string): boolean {
  if (rawId && state.deletedVideos[rawId]) return true;
  if (safeId && state.deletedVideos[safeId]) return true;
  return false;
}

function isQuizDeletedInState(state: PublicRelayState, rawId?: string, safeId?: string): boolean {
  if (rawId && state.deletedQuizzes[rawId]) return true;
  if (safeId && state.deletedQuizzes[safeId]) return true;
  return false;
}

function isPostDeletedInState(state: PublicRelayState, rawId?: string, safeId?: string): boolean {
  if (rawId && state.deletedPosts[rawId]) return true;
  if (safeId && state.deletedPosts[safeId]) return true;
  return false;
}

async function removeStoredVideoMedia(rawId: string): Promise<void> {
  const safeId = sanitizePublicDocId(rawId);
  if (!safeId) return;
  await fs.rm(path.join(PUBLIC_VIDEOS_DIR, safeId), { force: true }).catch(() => {});
  await fs.rm(path.join(PUBLIC_VIDEOS_DIR, `${safeId}.meta.json`), { force: true }).catch(() => {});
  await fs.rm(path.join(PUBLIC_VIDEOS_DIR, `${safeId}.tmp`), { force: true }).catch(() => {});
}

async function removeStoredPostAudio(rawId: string): Promise<void> {
  const safeId = sanitizePublicDocId(rawId);
  if (!safeId) return;
  await fs.rm(path.join(PUBLIC_POSTS_DIR, safeId), { force: true }).catch(() => {});
  await fs.rm(path.join(PUBLIC_POSTS_DIR, `${safeId}.meta.json`), { force: true }).catch(() => {});
  await fs.rm(path.join(PUBLIC_POSTS_DIR, `${safeId}.tmp`), { force: true }).catch(() => {});
}

async function ensurePublicDocDir(docId?: string): Promise<string> {
  await fs.mkdir(PUBLIC_DOCS_DIR, { recursive: true });
  if (!docId) return PUBLIC_DOCS_DIR;
  const safeId = sanitizePublicDocId(docId);
  if (!safeId) throw new Error('Invalid document id');
  const dir = path.join(PUBLIC_DOCS_DIR, safeId);
  await fs.mkdir(dir, { recursive: true });
  return dir;
}

// Instant real-time Server-Sent Events stream for cross-device sync (documents, videos, quizzes, comments, reminders, deletions)
app.get('/api/public-documents/stream', (req, res) => {
  res.setHeader('Content-Type', 'text/event-stream; charset=utf-8');
  res.setHeader('Cache-Control', 'no-cache, no-transform');
  res.setHeader('Connection', 'keep-alive');
  res.setHeader('X-Accel-Buffering', 'no');
  res.flushHeaders?.();

  res.write(`data: ${JSON.stringify({ type: 'connected', ts: Date.now() })}\n\n`);
  publicDocSseClients.add(res);

  const heartbeat = setInterval(() => {
    try {
      res.write(': keepalive\n\n');
    } catch {
      clearInterval(heartbeat);
      publicDocSseClients.delete(res);
    }
  }, 25000);

  req.on('close', () => {
    clearInterval(heartbeat);
    publicDocSseClients.delete(res);
  });
});

// List all shared documents + persistent deletedDocIds tombstones
app.get('/api/public-documents', async (_req, res) => {
  try {
    await ensurePublicDocDir();
    const state = await loadPublicState();
    const entries = await fs.readdir(PUBLIC_DOCS_DIR, { withFileTypes: true });
    const docs: any[] = [];
    for (const entry of entries) {
      if (!entry.isDirectory()) continue;
      if (isDocDeletedInState(state, entry.name, entry.name)) {
        fs.rm(path.join(PUBLIC_DOCS_DIR, entry.name), { recursive: true, force: true }).catch(() => {});
        continue;
      }
      const metaPath = path.join(PUBLIC_DOCS_DIR, entry.name, 'meta.json');
      try {
        const raw = await fs.readFile(metaPath, 'utf-8');
        const parsed = JSON.parse(raw);
        if (parsed && parsed.id) {
          if (isDocDeletedInState(state, parsed.id, entry.name)) {
            fs.rm(path.join(PUBLIC_DOCS_DIR, entry.name), { recursive: true, force: true }).catch(() => {});
            continue;
          }
          docs.push(parsed);
        }
      } catch {
        // skip incomplete/missing meta
      }
    }
    docs.sort(
      (a, b) =>
        new Date(b.updatedAt || b.createdAt || 0).getTime() -
        new Date(a.updatedAt || a.createdAt || 0).getTime()
    );
    return res.json({
      success: true,
      documents: docs,
      deletedDocIds: Object.keys(state.deletedDocuments),
    });
  } catch (err: any) {
    console.warn('Public documents list note:', err?.message);
    return res.json({ success: true, documents: [], deletedDocIds: [] });
  }
});

// Save or update document metadata (guarded against deleted tombstones so stale offline devices cannot resurrect)
app.post('/api/public-documents', async (req, res) => {
  try {
    const body = req.body || {};
    const rawId = typeof body.id === 'string' ? body.id.trim() : '';
    const safeId = sanitizePublicDocId(rawId);
    if (!safeId || typeof body.title !== 'string' || !body.title.trim()) {
      return res.status(400).json({ error: 'Invalid public document payload' });
    }

    const state = await loadPublicState();
    const bearer = await getBearerIdentity(req);
    if (isUserOrEmailBanned(state, bearer.uid || body.userId, bearer.email).banned) {
      return res.status(403).json({ error: 'User is banned', banned: true });
    }
    if (isDocDeletedInState(state, rawId, safeId)) {
      return res.json({ success: true, deleted: true, document: null });
    }

    const dir = await ensurePublicDocDir(safeId);
    const metaPath = path.join(dir, 'meta.json');

    let existing: any = null;
    try {
      const prevRaw = await fs.readFile(metaPath, 'utf-8');
      existing = JSON.parse(prevRaw);
    } catch {
      existing = null;
    }

    const nowIso = new Date().toISOString();
    const mergedMeta = {
      id: rawId,
      title: String(body.title).trim().slice(0, 200),
      subject: String(body.subject || existing?.subject || 'arabic').slice(0, 50),
      customSubjectName: String(body.customSubjectName ?? existing?.customSubjectName ?? '').slice(0, 100),
      docType: String(body.docType || existing?.docType || 'booklet').slice(0, 50),
      format: String(body.format || existing?.format || 'files').slice(0, 50),
      grade: String(body.grade || existing?.grade || 'الصف الخامس الابتدائي').slice(0, 100),
      term: String(body.term || existing?.term || 'term1').slice(0, 50),
      author: String(body.author || existing?.author || 'ناشر').slice(0, 100),
      description: String(body.description ?? existing?.description ?? '').slice(0, 2000),
      userId: String(body.userId || existing?.userId || 'public_publisher').slice(0, 128),
      averageRating: Number(body.averageRating ?? existing?.averageRating ?? 5),
      ratingsCount: Number(body.ratingsCount ?? existing?.ratingsCount ?? 0),
      comments: (() => {
        const mergedMap = new Map<string, any>();
        const existingList = Array.isArray(existing?.comments) ? existing.comments : [];
        const incomingList = Array.isArray(body.comments) ? body.comments : [];
        for (const c of [...existingList, ...incomingList]) {
          if (c && c.id) mergedMap.set(c.id, c);
        }
        return Array.from(mergedMap.values())
          .sort((a, b) => new Date(b?.createdAt || 0).getTime() - new Date(a?.createdAt || 0).getTime())
          .slice(0, 20);
      })(),
      bookmarks: Array.isArray(body.bookmarks) ? body.bookmarks.slice(0, 500) : (existing?.bookmarks || []),
      tags: Array.isArray(body.tags) ? body.tags.slice(0, 20) : (existing?.tags || []),
      pageCount: Math.max(1, Math.min(5000, Number(body.pageCount ?? existing?.pageCount ?? 1))),
      coverImageUrl:
        typeof body.coverImageUrl === 'string' && body.coverImageUrl.length > 100
          ? body.coverImageUrl
          : existing?.coverImageUrl || '',
      annotationsJson:
        typeof body.annotationsJson === 'string' && body.annotationsJson.length > 0
          ? body.annotationsJson
          : existing?.annotationsJson || '',
      createdAt: existing?.createdAt || body.createdAt || nowIso,
      updatedAt: nowIso,
    };

    await fs.writeFile(metaPath, JSON.stringify(mergedMeta), 'utf-8');
    broadcastPublicDocEvent({ type: 'doc_updated', doc: mergedMeta });
    return res.json({ success: true, document: mergedMeta });
  } catch (err: any) {
    console.warn('Public document save note:', err?.message);
    return res.status(500).json({ error: 'Failed to save public document' });
  }
});

// Upload original pages in batches for any document (supports 1..5000 pages, guarded against tombstones)
app.post('/api/public-documents/:id/pages', async (req, res) => {
  try {
    const rawId = typeof req.params.id === 'string' ? req.params.id.trim() : '';
    const safeId = sanitizePublicDocId(rawId);
    if (!safeId) {
      return res.status(400).json({ error: 'Invalid document id' });
    }

    const state = await loadPublicState();
    const bearer = await getBearerIdentity(req);
    if (isUserOrEmailBanned(state, bearer.uid, bearer.email).banned) {
      return res.status(403).json({ error: 'User is banned', banned: true });
    }
    if (isDocDeletedInState(state, rawId, safeId)) {
      return res.json({ success: true, deleted: true, savedCount: 0 });
    }

    const pages = Array.isArray(req.body?.pages) ? req.body.pages : [];
    if (pages.length === 0) {
      return res.json({ success: true, savedCount: 0 });
    }

    const dir = await ensurePublicDocDir(safeId);
    let savedCount = 0;
    const savedPageNumbers: number[] = [];
    let resolvedDocId = rawId;

    for (const item of pages.slice(0, 25)) {
      const pageNumber = Math.round(Number(item?.pageNumber));
      const imageUrl = typeof item?.imageUrl === 'string' ? item.imageUrl : '';
      if (!Number.isFinite(pageNumber) || pageNumber < 1 || pageNumber > 5000) continue;
      if (!imageUrl || imageUrl === 'data:,' || imageUrl.startsWith('data:image/svg+xml') || imageUrl.length < 100) {
        continue;
      }

      const pagePayload = {
        pageNumber,
        imageUrl,
        annotationsJson: typeof item?.annotationsJson === 'string' ? item.annotationsJson : '',
        updatedAt: new Date().toISOString(),
      };
      const pagePath = path.join(dir, `p_${pageNumber}.json`);
      await fs.writeFile(pagePath, JSON.stringify(pagePayload), 'utf-8');
      savedCount++;
      savedPageNumbers.push(pageNumber);

      // Backfill coverImageUrl in meta.json from page 1 if missing
      if (pageNumber === 1) {
        try {
          const metaPath = path.join(dir, 'meta.json');
          const rawMeta = await fs.readFile(metaPath, 'utf-8');
          const parsedMeta = JSON.parse(rawMeta);
          if (parsedMeta?.id) resolvedDocId = parsedMeta.id;
          if (parsedMeta && (!parsedMeta.coverImageUrl || parsedMeta.coverImageUrl.length < 100)) {
            parsedMeta.coverImageUrl = imageUrl;
            await fs.writeFile(metaPath, JSON.stringify(parsedMeta), 'utf-8');
          }
        } catch {
          // ignore if meta not written yet
        }
      }
    }

    if (savedPageNumbers.length > 0) {
      broadcastPublicDocEvent({
        type: 'pages_updated',
        docId: resolvedDocId,
        pageNumbers: savedPageNumbers,
      });
    }

    return res.json({ success: true, savedCount });
  } catch (err: any) {
    console.warn('Public document pages upload note:', err?.message);
    return res.status(500).json({ error: 'Failed to save document pages' });
  }
});

// Get chunked range or explicit list of pages (?nums=1,2,3 or ?from=1&to=10)
app.get('/api/public-documents/:id/pages', async (req, res) => {
  try {
    const rawId = typeof req.params.id === 'string' ? req.params.id.trim() : '';
    const safeId = sanitizePublicDocId(rawId);
    if (!safeId) {
      return res.json({ success: true, pages: [] });
    }
    const state = await loadPublicState();
    if (isDocDeletedInState(state, rawId, safeId)) {
      return res.json({ success: true, pages: [], deleted: true });
    }
    const dir = path.join(PUBLIC_DOCS_DIR, safeId);

    let targetNums: number[] = [];
    if (typeof req.query.nums === 'string' && req.query.nums.trim()) {
      targetNums = req.query.nums
        .split(',')
        .map((n) => parseInt(n.trim(), 10))
        .filter((n) => Number.isFinite(n) && n >= 1 && n <= 5000)
        .slice(0, 25);
    } else {
      const from = Math.max(1, parseInt(String(req.query.from || '1'), 10) || 1);
      const to = Math.min(5000, Math.max(from, parseInt(String(req.query.to || String(from + 7)), 10) || from + 7));
      for (let p = from; p <= Math.min(to, from + 24); p++) {
        targetNums.push(p);
      }
    }

    const pages: any[] = [];
    for (const num of targetNums) {
      try {
        const raw = await fs.readFile(path.join(dir, `p_${num}.json`), 'utf-8');
        const parsed = JSON.parse(raw);
        if (parsed && typeof parsed.imageUrl === 'string' && parsed.imageUrl.length >= 100) {
          pages.push(parsed);
        }
      } catch {
        // page file not uploaded yet
      }
    }

    return res.json({ success: true, pages });
  } catch (err: any) {
    console.warn('Public document pages batch fetch note:', err?.message);
    return res.json({ success: true, pages: [] });
  }
});

// Get single original page
app.get('/api/public-documents/:id/pages/:pageNumber', async (req, res) => {
  try {
    const rawId = typeof req.params.id === 'string' ? req.params.id.trim() : '';
    const safeId = sanitizePublicDocId(rawId);
    const pageNumber = parseInt(req.params.pageNumber, 10);
    if (!safeId || !Number.isFinite(pageNumber) || pageNumber < 1 || pageNumber > 5000) {
      return res.json({ success: true, page: null });
    }
    const state = await loadPublicState();
    if (isDocDeletedInState(state, rawId, safeId)) {
      return res.json({ success: true, page: null, deleted: true });
    }
    const pagePath = path.join(PUBLIC_DOCS_DIR, safeId, `p_${pageNumber}.json`);
    try {
      const raw = await fs.readFile(pagePath, 'utf-8');
      const parsed = JSON.parse(raw);
      return res.json({ success: true, page: parsed });
    } catch {
      return res.json({ success: true, page: null });
    }
  } catch (err: any) {
    console.warn('Public document single page fetch note:', err?.message);
    return res.json({ success: true, page: null });
  }
});

// Delete a shared public document and store persistent tombstone
app.delete('/api/public-documents/:id', async (req, res) => {
  try {
    const rawId = typeof req.params.id === 'string' ? req.params.id.trim() : '';
    const safeId = sanitizePublicDocId(rawId);
    if (!safeId) {
      return res.json({ success: true });
    }
    const state = await loadPublicState();
    const bearer = await getBearerIdentity(req);
    if (isUserOrEmailBanned(state, bearer.uid, bearer.email).banned) {
      return res.status(403).json({ error: 'User is banned', banned: true });
    }
    const dir = path.join(PUBLIC_DOCS_DIR, safeId);
    let docId = rawId;
    try {
      const rawMeta = await fs.readFile(path.join(dir, 'meta.json'), 'utf-8');
      const parsedMeta = JSON.parse(rawMeta);
      if (parsedMeta?.id) docId = parsedMeta.id;
    } catch {
      // ignore
    }
    await fs.rm(dir, { recursive: true, force: true });

    const now = Date.now();
    state.deletedDocuments[docId] = now;
    if (rawId) state.deletedDocuments[rawId] = now;
    state.deletedDocuments[safeId] = now;
    await persistPublicState();

    broadcastPublicDocEvent({ type: 'doc_deleted', docId });
    return res.json({ success: true, docId });
  } catch (err: any) {
    console.warn('Public document delete note:', err?.message);
    return res.json({ success: true });
  }
});

// Unified zero-login public sync state (videos, quizzes, comments, reminders + all deletion tombstones)
app.get('/api/public-sync', async (_req, res) => {
  try {
    const state = await loadPublicState();
    const videos = Object.values(state.videos)
      .filter((v: any) => v?.id && !isVideoDeletedInState(state, v.id, sanitizePublicDocId(v.id)))
      .sort(
        (a: any, b: any) =>
          new Date(b.updatedAt || b.createdAt || 0).getTime() -
          new Date(a.updatedAt || a.createdAt || 0).getTime()
      );
    const quizzes = Object.values(state.quizzes)
      .filter((q: any) => q?.id && !isQuizDeletedInState(state, q.id, sanitizePublicDocId(q.id)))
      .sort(
        (a: any, b: any) =>
          new Date(b.createdAt || 0).getTime() -
          new Date(a.createdAt || 0).getTime()
      );
    const comments = Object.values(state.comments)
      .filter((c: any) => c?.id && !state.deletedComments[c.id])
      .sort(
        (a: any, b: any) =>
          new Date(b.createdAt || 0).getTime() -
          new Date(a.createdAt || 0).getTime()
      );
    const posts = Object.values(state.posts)
      .filter((p: any) => p?.id && !isPostDeletedInState(state, p.id, sanitizePublicDocId(p.id)))
      .sort(
        (a: any, b: any) =>
          new Date(b.createdAt || 0).getTime() -
          new Date(a.createdAt || 0).getTime()
      );

    return res.json({
      success: true,
      videos,
      deletedVideoIds: Object.keys(state.deletedVideos),
      quizzes,
      deletedQuizIds: Object.keys(state.deletedQuizzes),
      comments,
      deletedCommentIds: Object.keys(state.deletedComments),
      deletedReminderIds: Object.keys(state.deletedReminders),
      posts,
      deletedPostIds: Object.keys(state.deletedPosts),
      subscriberCounts: computeSubscriberCounts(state),
    });
  } catch (err: any) {
    console.warn('Public sync fetch note:', err?.message);
    return res.json({
      success: true,
      videos: [],
      deletedVideoIds: [],
      quizzes: [],
      deletedQuizIds: [],
      comments: [],
      deletedCommentIds: [],
      deletedReminderIds: [],
      posts: [],
      deletedPostIds: [],
      subscriberCounts: {},
    });
  }
});

// Upload raw binary video media for cross-device playback (zero login required)
app.post('/api/public-videos/:id/media', async (req, res) => {
  try {
    const rawId = typeof req.params.id === 'string' ? req.params.id.trim() : '';
    const safeId = sanitizePublicDocId(rawId);
    if (!safeId) {
      return res.status(400).json({ error: 'Invalid video id' });
    }

    const state = await loadPublicState();
    if (isVideoDeletedInState(state, rawId, safeId)) {
      req.resume();
      return res.json({ success: true, deleted: true, videoUrl: '' });
    }

    await fs.mkdir(PUBLIC_VIDEOS_DIR, { recursive: true });
    const mediaPath = path.join(PUBLIC_VIDEOS_DIR, safeId);
    const tmpPath = path.join(PUBLIC_VIDEOS_DIR, `${safeId}.tmp`);
    const metaPath = path.join(PUBLIC_VIDEOS_DIR, `${safeId}.meta.json`);
    const contentType = String(req.headers['content-type'] || 'video/mp4').split(';')[0].trim() || 'video/mp4';

    let bytesWritten = 0;
    await new Promise<void>((resolve, reject) => {
      const ws = fsSync.createWriteStream(tmpPath);
      req.on('data', (chunk: Buffer) => {
        bytesWritten += chunk.length;
      });
      req.on('error', (err) => {
        ws.destroy();
        reject(err);
      });
      ws.on('error', reject);
      ws.on('finish', resolve);
      req.pipe(ws);
    });

    if (bytesWritten <= 0) {
      await fs.rm(tmpPath, { force: true }).catch(() => {});
      return res.status(400).json({ error: 'Empty video payload' });
    }

    // Re-check tombstone in case deleted mid-upload
    const latestState = await loadPublicState();
    if (isVideoDeletedInState(latestState, rawId, safeId)) {
      await fs.rm(tmpPath, { force: true }).catch(() => {});
      return res.json({ success: true, deleted: true, videoUrl: '' });
    }

    await fs.rename(tmpPath, mediaPath);
    await fs.writeFile(
      metaPath,
      JSON.stringify({ mimeType: contentType, size: bytesWritten, updatedAt: new Date().toISOString() }),
      'utf-8'
    );

    const mediaUrl = `/api/public-videos/${encodeURIComponent(rawId)}/media`;
    if (latestState.videos[rawId]) {
      latestState.videos[rawId].videoUrl = mediaUrl;
      latestState.videos[rawId].updatedAt = new Date().toISOString();
      await persistPublicState();
      broadcastPublicDocEvent({ type: 'video_updated', video: latestState.videos[rawId] });
    }

    return res.json({ success: true, videoUrl: mediaUrl, size: bytesWritten });
  } catch (err: any) {
    console.warn('Public video media upload note:', err?.message);
    return res.status(500).json({ error: 'Failed to store public video media' });
  }
});

// Stream stored public video media with HTTP Byte-Range support for desktop & mobile browsers
const handleServePublicVideoMedia = async (req: express.Request, res: express.Response) => {
  try {
    const rawId = typeof req.params.id === 'string' ? req.params.id.trim() : '';
    const safeId = sanitizePublicDocId(rawId);
    if (!safeId) {
      return res.status(404).end();
    }

    const state = await loadPublicState();
    if (isVideoDeletedInState(state, rawId, safeId)) {
      return res.status(404).end();
    }

    const mediaPath = path.join(PUBLIC_VIDEOS_DIR, safeId);
    const metaPath = path.join(PUBLIC_VIDEOS_DIR, `${safeId}.meta.json`);
    let stat: fsSync.Stats;
    try {
      stat = await fs.stat(mediaPath);
    } catch {
      return res.status(404).end();
    }

    let mimeType = 'video/mp4';
    try {
      const metaRaw = await fs.readFile(metaPath, 'utf-8');
      const metaParsed = JSON.parse(metaRaw);
      if (typeof metaParsed?.mimeType === 'string' && metaParsed.mimeType) {
        mimeType = metaParsed.mimeType;
      }
    } catch {
      // default video/mp4
    }

    const fileSize = stat.size;
    const range = req.headers.range;
    res.setHeader('Accept-Ranges', 'bytes');
    res.setHeader('Content-Type', mimeType);
    res.setHeader('Cache-Control', 'public, max-age=86400');

    if (range) {
      const match = /^bytes=(\d*)-(\d*)$/.exec(range);
      if (!match) {
        res.setHeader('Content-Range', `bytes */${fileSize}`);
        return res.status(416).end();
      }
      const start = match[1] ? parseInt(match[1], 10) : 0;
      const end = match[2] ? Math.min(fileSize - 1, parseInt(match[2], 10)) : fileSize - 1;
      if (Number.isNaN(start) || Number.isNaN(end) || start > end || start >= fileSize) {
        res.setHeader('Content-Range', `bytes */${fileSize}`);
        return res.status(416).end();
      }
      const chunkSize = end - start + 1;
      res.status(206);
      res.setHeader('Content-Range', `bytes ${start}-${end}/${fileSize}`);
      res.setHeader('Content-Length', String(chunkSize));
      if (req.method === 'HEAD') return res.end();
      const stream = fsSync.createReadStream(mediaPath, { start, end });
      stream.on('error', () => {
        if (!res.headersSent) res.status(500);
        res.end();
      });
      stream.pipe(res);
      return;
    }

    res.status(200);
    res.setHeader('Content-Length', String(fileSize));
    if (req.method === 'HEAD') return res.end();
    const stream = fsSync.createReadStream(mediaPath);
    stream.on('error', () => {
      if (!res.headersSent) res.status(500);
      res.end();
    });
    stream.pipe(res);
  } catch (err: any) {
    console.warn('Public video media serve note:', err?.message);
    if (!res.headersSent) res.status(500);
    res.end();
  }
};

app.get('/api/public-videos/:id/media', handleServePublicVideoMedia);
app.head('/api/public-videos/:id/media', handleServePublicVideoMedia);

// Public Videos (Shorts & Lessons)
app.post('/api/public-videos', async (req, res) => {
  try {
    const v = req.body || {};
    const id = typeof v.id === 'string' ? v.id.trim() : '';
    const safeId = sanitizePublicDocId(id);
    if (!id || !safeId) {
      return res.status(400).json({ error: 'Video id is required' });
    }
    const state = await loadPublicState();
    const bearer = await getBearerIdentity(req);
    if (isUserOrEmailBanned(state, bearer.uid || v.userId, bearer.email).banned) {
      return res.status(403).json({ error: 'User is banned', banned: true });
    }
    if (isVideoDeletedInState(state, id, safeId)) {
      return res.json({ success: true, deleted: true });
    }

    let safeVideoUrl =
      typeof v.videoUrl === 'string' && !v.videoUrl.startsWith('blob:') ? v.videoUrl : '';
    if (!safeVideoUrl) {
      try {
        await fs.access(path.join(PUBLIC_VIDEOS_DIR, safeId));
        safeVideoUrl = `/api/public-videos/${encodeURIComponent(id)}/media`;
      } catch {
        // no uploaded media on disk yet
      }
    }
    const safeThumbUrl =
      typeof v.thumbnailUrl === 'string' && !v.thumbnailUrl.startsWith('blob:') ? v.thumbnailUrl : '';
    const existing = state.videos[id] || {};
    const nowIso = new Date().toISOString();

    const savedVideo = {
      id,
      title: String(v.title || existing.title || 'فيديو تعليمي').slice(0, 200),
      description: String(v.description ?? existing.description ?? '').slice(0, 2000),
      videoUrl: safeVideoUrl || existing.videoUrl || '',
      thumbnailUrl: safeThumbUrl || existing.thumbnailUrl || '',
      durationSeconds: Math.max(1, Math.round(Number(v.durationSeconds ?? existing.durationSeconds ?? 30))),
      type: (v.type || existing.type) === 'lesson' ? 'lesson' : 'shorts',
      subject: String(v.subject || existing.subject || 'arabic').slice(0, 50),
      grade: String(v.grade || existing.grade || 'الصف الخامس الابتدائي').slice(0, 100),
      userId: String(v.userId || existing.userId || 'public_publisher').slice(0, 128),
      author: String(v.author || existing.author || 'ناشر').slice(0, 100),
      authorPhoto: String(v.authorPhoto ?? existing.authorPhoto ?? '').slice(0, 195000),
      likesCount: Math.max(0, Math.round(Number(v.likesCount ?? existing.likesCount ?? 0))),
      sharesCount: Math.max(0, Math.round(Number(v.sharesCount ?? existing.sharesCount ?? 0))),
      commentsCount: Math.max(0, Math.round(Number(v.commentsCount ?? existing.commentsCount ?? 0))),
      comments: Array.isArray(existing.comments) ? existing.comments : [],
      createdAt: existing.createdAt || v.createdAt || nowIso,
      updatedAt: nowIso,
    };

    state.videos[id] = savedVideo;
    await persistPublicState();
    broadcastPublicDocEvent({ type: 'video_updated', video: savedVideo });
    return res.json({ success: true, video: savedVideo });
  } catch (err: any) {
    console.warn('Public video save note:', err?.message);
    return res.status(500).json({ error: 'Failed to save public video' });
  }
});

app.post('/api/public-videos/delete-batch', async (req, res) => {
  try {
    const ids = Array.isArray(req.body?.ids)
      ? req.body.ids.filter((id: unknown): id is string => typeof id === 'string' && id.trim().length > 0)
      : [];
    if (ids.length === 0) return res.json({ success: true, deletedIds: [] });
    const state = await loadPublicState();
    const now = Date.now();
    for (const rawId of ids) {
      const id = rawId.trim();
      const safeId = sanitizePublicDocId(id);
      delete state.videos[id];
      state.deletedVideos[id] = now;
      if (safeId) state.deletedVideos[safeId] = now;
      await removeStoredVideoMedia(id);
    }
    await persistPublicState();
    broadcastPublicDocEvent({ type: 'videos_deleted_batch', videoIds: ids });
    return res.json({ success: true, deletedIds: ids });
  } catch (err: any) {
    console.warn('Public video batch delete note:', err?.message);
    return res.json({ success: true, deletedIds: [] });
  }
});

app.delete('/api/public-videos/:id', async (req, res) => {
  try {
    const id = typeof req.params.id === 'string' ? req.params.id.trim() : '';
    const safeId = sanitizePublicDocId(id);
    if (!id) return res.json({ success: true });
    const state = await loadPublicState();
    const bearer = await getBearerIdentity(req);
    if (isUserOrEmailBanned(state, bearer.uid, bearer.email).banned) {
      return res.status(403).json({ error: 'User is banned', banned: true });
    }
    const now = Date.now();
    delete state.videos[id];
    state.deletedVideos[id] = now;
    if (safeId) state.deletedVideos[safeId] = now;
    await removeStoredVideoMedia(id);
    await persistPublicState();
    broadcastPublicDocEvent({ type: 'video_deleted', videoId: id });
    return res.json({ success: true, videoId: id });
  } catch (err: any) {
    console.warn('Public video delete note:', err?.message);
    return res.json({ success: true });
  }
});

// Public Quizzes
app.post('/api/public-quizzes', async (req, res) => {
  try {
    const q = req.body || {};
    const id = typeof q.id === 'string' ? q.id.trim() : '';
    const safeId = sanitizePublicDocId(id);
    if (!id || !safeId) {
      return res.status(400).json({ error: 'Quiz id is required' });
    }
    const state = await loadPublicState();
    const bearer = await getBearerIdentity(req);
    if (isUserOrEmailBanned(state, bearer.uid || q.userId, bearer.email).banned) {
      return res.status(403).json({ error: 'User is banned', banned: true });
    }
    if (isQuizDeletedInState(state, id, safeId)) {
      return res.json({ success: true, deleted: true });
    }

    const existing = state.quizzes[id] || {};
    const questions = Array.isArray(q.questions) ? q.questions : (existing.questions || []);
    const savedQuiz = {
      id,
      userId: String(q.userId || existing.userId || 'public_publisher').slice(0, 128),
      author: String(q.author || existing.author || 'معلم').slice(0, 100),
      title: String(q.title || existing.title || 'اختبار تفاعلي').slice(0, 200),
      grade: String(q.grade || existing.grade || 'الصف الخامس الابتدائي').slice(0, 100),
      durationMode: (q.durationMode || existing.durationMode) === 'temporary' ? 'temporary' : 'always',
      expireDate: q.expireDate || existing.expireDate || undefined,
      totalQuestions: Math.max(0, Math.round(Number(q.totalQuestions ?? questions.length ?? 0))),
      questions,
      subject: String(q.subject || existing.subject || 'arabic').slice(0, 50),
      attemptsCount: Math.max(0, Math.round(Number(q.attemptsCount ?? existing.attemptsCount ?? 0))),
      createdAt: existing.createdAt || q.createdAt || new Date().toISOString(),
    };

    state.quizzes[id] = savedQuiz;
    await persistPublicState();
    broadcastPublicDocEvent({ type: 'quiz_updated', quiz: savedQuiz });
    return res.json({ success: true, quiz: savedQuiz });
  } catch (err: any) {
    console.warn('Public quiz save note:', err?.message);
    return res.status(500).json({ error: 'Failed to save public quiz' });
  }
});

app.post('/api/public-quizzes/delete-batch', async (req, res) => {
  try {
    const ids = Array.isArray(req.body?.ids)
      ? req.body.ids.filter((id: unknown): id is string => typeof id === 'string' && id.trim().length > 0)
      : [];
    if (ids.length === 0) return res.json({ success: true, deletedIds: [] });
    const state = await loadPublicState();
    const now = Date.now();
    for (const rawId of ids) {
      const id = rawId.trim();
      const safeId = sanitizePublicDocId(id);
      delete state.quizzes[id];
      state.deletedQuizzes[id] = now;
      if (safeId) state.deletedQuizzes[safeId] = now;
    }
    await persistPublicState();
    broadcastPublicDocEvent({ type: 'quizzes_deleted_batch', quizIds: ids });
    return res.json({ success: true, deletedIds: ids });
  } catch (err: any) {
    console.warn('Public quiz batch delete note:', err?.message);
    return res.json({ success: true, deletedIds: [] });
  }
});

app.delete('/api/public-quizzes/:id', async (req, res) => {
  try {
    const id = typeof req.params.id === 'string' ? req.params.id.trim() : '';
    const safeId = sanitizePublicDocId(id);
    if (!id) return res.json({ success: true });
    const state = await loadPublicState();
    const bearer = await getBearerIdentity(req);
    if (isUserOrEmailBanned(state, bearer.uid, bearer.email).banned) {
      return res.status(403).json({ error: 'User is banned', banned: true });
    }
    const now = Date.now();
    delete state.quizzes[id];
    state.deletedQuizzes[id] = now;
    if (safeId) state.deletedQuizzes[safeId] = now;
    await persistPublicState();
    broadcastPublicDocEvent({ type: 'quiz_deleted', quizId: id });
    return res.json({ success: true, quizId: id });
  } catch (err: any) {
    console.warn('Public quiz delete note:', err?.message);
    return res.json({ success: true });
  }
});

// Public Comments & Deletions
app.get('/api/public-comments', async (req, res) => {
  try {
    const targetId = typeof req.query.targetId === 'string' ? req.query.targetId.trim() : '';
    const state = await loadPublicState();
    const comments = Object.values(state.comments)
      .filter((c: any) => c?.id && !state.deletedComments[c.id] && (!targetId || c.targetId === targetId))
      .sort(
        (a: any, b: any) =>
          new Date(b.createdAt || 0).getTime() -
          new Date(a.createdAt || 0).getTime()
      );
    return res.json({
      success: true,
      comments,
      deletedCommentIds: Object.keys(state.deletedComments),
    });
  } catch (err: any) {
    console.warn('Public comments fetch note:', err?.message);
    return res.json({ success: true, comments: [], deletedCommentIds: [] });
  }
});

app.post('/api/public-comments', async (req, res) => {
  try {
    const c = req.body || {};
    const id = typeof c.id === 'string' ? c.id.trim() : '';
    const targetId = typeof c.targetId === 'string' ? c.targetId.trim() : '';
    if (!id || !targetId) {
      return res.status(400).json({ error: 'Comment id and targetId are required' });
    }
    const state = await loadPublicState();
    const bearer = await getBearerIdentity(req);
    if (isUserOrEmailBanned(state, bearer.uid || c.userId, bearer.email).banned) {
      return res.status(403).json({ error: 'User is banned', banned: true });
    }
    if (state.deletedComments[id]) {
      return res.json({ success: true, deleted: true });
    }

    const existing = state.comments[id] || {};
    const incomingPhoto = typeof c.userPhotoURL === 'string' ? c.userPhotoURL.slice(0, 195000) : undefined;
    const rawTargetType = c.targetType || existing.targetType;
    const safeTargetType =
      rawTargetType === 'document' ? 'document' : rawTargetType === 'post' ? 'post' : 'video';
    const savedComment = {
      id,
      targetId,
      targetType: safeTargetType,
      userId: String(c.userId || existing.userId || 'guest_student').slice(0, 128),
      userName: String(c.userName || existing.userName || 'طالب').slice(0, 100),
      userPhotoURL: incomingPhoto !== undefined ? incomingPhoto : existing.userPhotoURL,
      role: ['student', 'teacher', 'parent'].includes(c.role || existing.role) ? (c.role || existing.role) : 'student',
      content: String(c.content !== undefined ? c.content : existing.content || '').slice(0, 2000),
      likesCount: Math.max(0, Math.round(Number(c.likesCount ?? existing.likesCount ?? 0))),
      createdAt: existing.createdAt || c.createdAt || new Date().toISOString(),
    };

    state.comments[id] = savedComment;
    await persistPublicState();
    broadcastPublicDocEvent({ type: 'comment_updated', comment: savedComment });
    return res.json({ success: true, comment: savedComment });
  } catch (err: any) {
    console.warn('Public comment save note:', err?.message);
    return res.status(500).json({ error: 'Failed to save public comment' });
  }
});

app.delete('/api/public-comments/:id', async (req, res) => {
  try {
    const id = typeof req.params.id === 'string' ? req.params.id.trim() : '';
    if (!id) return res.json({ success: true });
    const state = await loadPublicState();
    const bearer = await getBearerIdentity(req);
    if (isUserOrEmailBanned(state, bearer.uid, bearer.email).banned) {
      return res.status(403).json({ error: 'User is banned', banned: true });
    }
    const targetId =
      (typeof req.query.targetId === 'string' && req.query.targetId.trim()) ||
      stateTargetIdFallback(state, id);
    delete state.comments[id];
    state.deletedComments[id] = Date.now();
    await persistPublicState();
    broadcastPublicDocEvent({ type: 'comment_deleted', commentId: id, targetId });
    return res.json({ success: true, commentId: id });
  } catch (err: any) {
    console.warn('Public comment delete note:', err?.message);
    return res.json({ success: true });
  }
});

function stateTargetIdFallback(state: PublicRelayState | null, commentId: string): string {
  return state?.comments?.[commentId]?.targetId || '';
}

// Public Reminder Deletion Tombstone
app.delete('/api/public-reminders/:id', async (req, res) => {
  try {
    const id = typeof req.params.id === 'string' ? req.params.id.trim() : '';
    if (!id) return res.json({ success: true });
    const state = await loadPublicState();
    state.deletedReminders[id] = Date.now();
    await persistPublicState();
    broadcastPublicDocEvent({ type: 'reminder_deleted', reminderId: id });
    return res.json({ success: true, reminderId: id });
  } catch (err: any) {
    console.warn('Public reminder delete note:', err?.message);
    return res.json({ success: true });
  }
});

// Public Profile Posts (Text, Image, and Song/Audio track)
app.post('/api/public-posts/:id/audio', async (req, res) => {
  try {
    const rawId = typeof req.params.id === 'string' ? req.params.id.trim() : '';
    const safeId = sanitizePublicDocId(rawId);
    if (!safeId) {
      return res.status(400).json({ error: 'Invalid post id' });
    }

    const state = await loadPublicState();
    if (isPostDeletedInState(state, rawId, safeId)) {
      req.resume();
      return res.json({ success: true, deleted: true, audioUrl: '' });
    }

    await fs.mkdir(PUBLIC_POSTS_DIR, { recursive: true });
    const mediaPath = path.join(PUBLIC_POSTS_DIR, safeId);
    const tmpPath = path.join(PUBLIC_POSTS_DIR, `${safeId}.tmp`);
    const metaPath = path.join(PUBLIC_POSTS_DIR, `${safeId}.meta.json`);
    const contentType = String(req.headers['content-type'] || 'audio/mpeg').split(';')[0].trim() || 'audio/mpeg';

    let bytesWritten = 0;
    await new Promise<void>((resolve, reject) => {
      const ws = fsSync.createWriteStream(tmpPath);
      req.on('data', (chunk: Buffer) => {
        bytesWritten += chunk.length;
      });
      req.on('error', (err) => {
        ws.destroy();
        reject(err);
      });
      ws.on('error', reject);
      ws.on('finish', resolve);
      req.pipe(ws);
    });

    if (bytesWritten <= 0) {
      await fs.rm(tmpPath, { force: true }).catch(() => {});
      return res.status(400).json({ error: 'Empty audio payload' });
    }

    const latestState = await loadPublicState();
    if (isPostDeletedInState(latestState, rawId, safeId)) {
      await fs.rm(tmpPath, { force: true }).catch(() => {});
      return res.json({ success: true, deleted: true, audioUrl: '' });
    }

    await fs.rename(tmpPath, mediaPath);
    await fs.writeFile(
      metaPath,
      JSON.stringify({ mimeType: contentType, size: bytesWritten, updatedAt: new Date().toISOString() }),
      'utf-8'
    );

    const audioUrl = `/api/public-posts/${encodeURIComponent(rawId)}/audio`;
    if (latestState.posts[rawId]) {
      latestState.posts[rawId].audioUrl = audioUrl;
      latestState.posts[rawId].updatedAt = new Date().toISOString();
      await persistPublicState();
      broadcastPublicDocEvent({ type: 'post_updated', post: latestState.posts[rawId] });
    }

    return res.json({ success: true, audioUrl, size: bytesWritten });
  } catch (err: any) {
    console.warn('Public post audio upload note:', err?.message);
    return res.status(500).json({ error: 'Failed to store post audio' });
  }
});

const handleServePublicPostAudio = async (req: express.Request, res: express.Response) => {
  try {
    const rawId = typeof req.params.id === 'string' ? req.params.id.trim() : '';
    const safeId = sanitizePublicDocId(rawId);
    if (!safeId) {
      return res.status(404).end();
    }

    const state = await loadPublicState();
    if (isPostDeletedInState(state, rawId, safeId)) {
      return res.status(404).end();
    }

    const mediaPath = path.join(PUBLIC_POSTS_DIR, safeId);
    const metaPath = path.join(PUBLIC_POSTS_DIR, `${safeId}.meta.json`);
    let stat: fsSync.Stats;
    try {
      stat = await fs.stat(mediaPath);
    } catch {
      return res.status(404).end();
    }

    let mimeType = 'audio/mpeg';
    try {
      const metaRaw = await fs.readFile(metaPath, 'utf-8');
      const metaParsed = JSON.parse(metaRaw);
      if (typeof metaParsed?.mimeType === 'string' && metaParsed.mimeType) {
        mimeType = metaParsed.mimeType;
      }
    } catch {
      // default audio/mpeg
    }

    const fileSize = stat.size;
    const range = req.headers.range;
    res.setHeader('Accept-Ranges', 'bytes');
    res.setHeader('Content-Type', mimeType);
    res.setHeader('Cache-Control', 'public, max-age=86400');

    if (range) {
      const match = /^bytes=(\d*)-(\d*)$/.exec(range);
      if (!match) {
        res.setHeader('Content-Range', `bytes */${fileSize}`);
        return res.status(416).end();
      }
      const start = match[1] ? parseInt(match[1], 10) : 0;
      const end = match[2] ? Math.min(fileSize - 1, parseInt(match[2], 10)) : fileSize - 1;
      if (Number.isNaN(start) || Number.isNaN(end) || start > end || start >= fileSize) {
        res.setHeader('Content-Range', `bytes */${fileSize}`);
        return res.status(416).end();
      }
      const chunkSize = end - start + 1;
      res.status(206);
      res.setHeader('Content-Range', `bytes ${start}-${end}/${fileSize}`);
      res.setHeader('Content-Length', String(chunkSize));
      if (req.method === 'HEAD') return res.end();
      const stream = fsSync.createReadStream(mediaPath, { start, end });
      stream.on('error', () => {
        if (!res.headersSent) res.status(500);
        res.end();
      });
      stream.pipe(res);
      return;
    }

    res.status(200);
    res.setHeader('Content-Length', String(fileSize));
    if (req.method === 'HEAD') return res.end();
    const stream = fsSync.createReadStream(mediaPath);
    stream.on('error', () => {
      if (!res.headersSent) res.status(500);
      res.end();
    });
    stream.pipe(res);
  } catch (err: any) {
    console.warn('Public post audio serve note:', err?.message);
    if (!res.headersSent) res.status(500);
    res.end();
  }
};

app.get('/api/public-posts/:id/audio', handleServePublicPostAudio);
app.head('/api/public-posts/:id/audio', handleServePublicPostAudio);

app.post('/api/public-posts', async (req, res) => {
  try {
    const p = req.body || {};
    const id = typeof p.id === 'string' ? p.id.trim() : '';
    const safeId = sanitizePublicDocId(id);
    if (!id || !safeId) {
      return res.status(400).json({ error: 'Post id is required' });
    }
    const state = await loadPublicState();
    const bearer = await getBearerIdentity(req);
    if (isUserOrEmailBanned(state, bearer.uid || p.userId, bearer.email).banned) {
      return res.status(403).json({ error: 'User is banned', banned: true });
    }
    if (isPostDeletedInState(state, id, safeId)) {
      return res.json({ success: true, deleted: true });
    }

    const existing = state.posts[id] || {};
    let safeAudioUrl =
      typeof p.audioUrl === 'string' && !p.audioUrl.startsWith('blob:') ? p.audioUrl : '';
    if (!safeAudioUrl) {
      try {
        await fs.access(path.join(PUBLIC_POSTS_DIR, safeId));
        safeAudioUrl = `/api/public-posts/${encodeURIComponent(id)}/audio`;
      } catch {
        // no uploaded audio on disk yet
      }
    }

    const nowIso = new Date().toISOString();
    const savedPost = {
      id,
      userId: String(p.userId || existing.userId || '').slice(0, 128),
      authorName: String(p.authorName || existing.authorName || 'مستخدم').slice(0, 100),
      authorPhoto: String(p.authorPhoto ?? existing.authorPhoto ?? '').slice(0, 195000),
      authorRole: ['student', 'teacher', 'parent'].includes(p.authorRole || existing.authorRole)
        ? (p.authorRole || existing.authorRole)
        : 'student',
      content: String(p.content !== undefined ? p.content : (existing.content || '')).slice(0, 5000),
      bgStyle: String(p.bgStyle || existing.bgStyle || 'default').slice(0, 30),
      bgImageUrl: typeof p.bgImageUrl === 'string' && !p.bgImageUrl.startsWith('blob:')
        ? p.bgImageUrl.slice(0, 745000)
        : (existing.bgImageUrl || ''),
      imageUrl: typeof p.imageUrl === 'string' && !p.imageUrl.startsWith('blob:')
        ? p.imageUrl.slice(0, 745000)
        : (existing.imageUrl || ''),
      audioUrl: safeAudioUrl || existing.audioUrl || '',
      audioTitle: String(p.audioTitle !== undefined ? p.audioTitle : (existing.audioTitle || '')).slice(0, 200),
      audioArtist: String(p.audioArtist !== undefined ? p.audioArtist : (existing.audioArtist || '')).slice(0, 100),
      likesCount: Math.max(0, Math.round(Number(p.likesCount ?? existing.likesCount ?? 0))),
      commentsCount: Math.max(0, Math.round(Number(p.commentsCount ?? existing.commentsCount ?? 0))),
      createdAt: existing.createdAt || p.createdAt || nowIso,
      updatedAt: nowIso,
    };

    state.posts[id] = savedPost;
    await persistPublicState();
    broadcastPublicDocEvent({ type: 'post_updated', post: savedPost });
    return res.json({ success: true, post: savedPost });
  } catch (err: any) {
    console.warn('Public post save note:', err?.message);
    return res.status(500).json({ error: 'Failed to save public post' });
  }
});

app.delete('/api/public-posts/:id', async (req, res) => {
  try {
    const id = typeof req.params.id === 'string' ? req.params.id.trim() : '';
    const safeId = sanitizePublicDocId(id);
    if (!id) return res.json({ success: true });
    const state = await loadPublicState();
    const bearer = await getBearerIdentity(req);
    if (isUserOrEmailBanned(state, bearer.uid, bearer.email).banned) {
      return res.status(403).json({ error: 'User is banned', banned: true });
    }
    const now = Date.now();
    delete state.posts[id];
    state.deletedPosts[id] = now;
    if (safeId) state.deletedPosts[safeId] = now;
    await removeStoredPostAudio(id);
    await persistPublicState();
    broadcastPublicDocEvent({ type: 'post_deleted', postId: id });
    return res.json({ success: true, postId: id });
  } catch (err: any) {
    console.warn('Public post delete note:', err?.message);
    return res.json({ success: true });
  }
});

// 10. User Presence, Site Ban Enforcement & Protected Admin Panel Endpoints
const ADMIN_PASS_SALT = 'qalami_admin_panel_v1_salt_2026';
const ADMIN_PASS_SCRYPT_HEX =
  'bb7aea3150ca636b8d08c84538868942c0478214cc15b51bf9c1f0f0812d043cda4ce684ef34540883bedd862a6673d6e6fb973a79019ed1699f65ccdd40a12c';
const adminSessionTokens = new Map<string, number>();
const ADMIN_SESSION_TTL_MS = 12 * 60 * 60 * 1000;
const adminFailedAttempts = new Map<string, { count: number; resetAt: number }>();

function verifyAdminPassword(candidate: string): boolean {
  const configured = process.env.ADMIN_PANEL_PASSWORD?.trim();
  if (configured) {
    const a = crypto.createHash('sha256').update(candidate).digest();
    const b = crypto.createHash('sha256').update(configured).digest();
    return a.length === b.length && crypto.timingSafeEqual(a, b);
  }
  try {
    const derived = crypto.scryptSync(candidate, ADMIN_PASS_SALT, 64);
    const expected = Buffer.from(ADMIN_PASS_SCRYPT_HEX, 'hex');
    return derived.length === expected.length && crypto.timingSafeEqual(derived, expected);
  } catch {
    return false;
  }
}

function purgeExpiredAdminSessions(): void {
  const now = Date.now();
  for (const [tok, exp] of adminSessionTokens.entries()) {
    if (exp <= now) adminSessionTokens.delete(tok);
  }
}

function requireAdminAuth(
  req: express.Request,
  res: express.Response,
  next: express.NextFunction
) {
  purgeExpiredAdminSessions();
  const authHeader = req.headers.authorization || '';
  if (!authHeader.startsWith('Bearer ')) {
    return res.status(401).json({ error: 'Admin authentication required' });
  }
  const token = authHeader.slice(7).trim();
  const expiresAt = token ? adminSessionTokens.get(token) : undefined;
  if (!expiresAt || expiresAt <= Date.now()) {
    return res.status(401).json({ error: 'Invalid or expired admin session' });
  }
  next();
}

async function readAllPublicDocumentsOnServer(state: PublicRelayState): Promise<any[]> {
  await ensurePublicDocDir();
  const entries = await fs.readdir(PUBLIC_DOCS_DIR, { withFileTypes: true });
  const docs: any[] = [];
  for (const entry of entries) {
    if (!entry.isDirectory()) continue;
    if (isDocDeletedInState(state, entry.name, entry.name)) continue;
    const metaPath = path.join(PUBLIC_DOCS_DIR, entry.name, 'meta.json');
    try {
      const raw = await fs.readFile(metaPath, 'utf-8');
      const parsed = JSON.parse(raw);
      if (parsed?.id && !isDocDeletedInState(state, parsed.id, entry.name)) {
        docs.push(parsed);
      }
    } catch {
      // skip incomplete meta
    }
  }
  docs.sort(
    (a, b) =>
      new Date(b.updatedAt || b.createdAt || 0).getTime() -
      new Date(a.updatedAt || a.createdAt || 0).getTime()
  );
  return docs;
}

app.post('/api/presence/register', requireAuth, async (req: AuthRequest, res) => {
  try {
    const authUser = req.user!;
    const body = req.body || {};
    const state = await loadPublicState();
    upsertServerUser(state, {
      uid: authUser.uid,
      email: authUser.email || '',
      name: typeof body.name === 'string' && body.name.trim() ? body.name : authUser.name || '',
      photoURL: typeof body.photoURL === 'string' && body.photoURL.trim() ? body.photoURL : authUser.picture || '',
      role: typeof body.role === 'string' ? body.role : undefined,
      grade: typeof body.grade === 'string' ? body.grade : undefined,
    });
    await persistPublicState();
    const banStatus = isUserOrEmailBanned(state, authUser.uid, authUser.email);
    return res.json({ success: true, banned: banStatus.banned, bannedAt: banStatus.bannedAt || null });
  } catch (err: any) {
    console.warn('Presence register note:', err?.message);
    return res.json({ success: true, banned: false });
  }
});

app.get('/api/ban-status', async (req, res) => {
  try {
    const state = await loadPublicState();
    let uid = typeof req.query.uid === 'string' ? req.query.uid.trim().slice(0, 128) : '';
    let email = typeof req.query.email === 'string' ? req.query.email.trim().slice(0, 200) : '';

    const authHeader = req.headers.authorization || '';
    if (authHeader.startsWith('Bearer ')) {
      try {
        const decoded = await adminAuth.verifyIdToken(authHeader.slice(7).trim());
        uid = decoded.uid;
        email = decoded.email || email;
      } catch {
        // fallback to query identifiers
      }
    }

    const status = isUserOrEmailBanned(state, uid, email);
    return res.json({ success: true, banned: status.banned, bannedAt: status.bannedAt || null });
  } catch (err: any) {
    console.warn('Ban status check note:', err?.message);
    return res.json({ success: true, banned: false });
  }
});

app.post('/api/admin/login', (req, res) => {
  const ip = String(req.ip || req.socket.remoteAddress || 'unknown');
  const now = Date.now();
  const attempt = adminFailedAttempts.get(ip);
  if (attempt && attempt.resetAt > now && attempt.count >= 20) {
    return res.status(429).json({ error: 'تم تجاوز عدد المحاولات المسموح بها مؤقتاً. انتظر قليلاً.' });
  }

  const password = typeof req.body?.password === 'string' ? req.body.password : '';
  if (!password || password.length > 200 || !verifyAdminPassword(password)) {
    const nextCount = attempt && attempt.resetAt > now ? attempt.count + 1 : 1;
    adminFailedAttempts.set(ip, { count: nextCount, resetAt: now + 5 * 60 * 1000 });
    return res.status(401).json({ error: 'كلمة السر غير صحيحة' });
  }

  adminFailedAttempts.delete(ip);
  purgeExpiredAdminSessions();
  const token = crypto.randomBytes(32).toString('hex');
  adminSessionTokens.set(token, now + ADMIN_SESSION_TTL_MS);
  return res.json({ success: true, token });
});

app.post('/api/admin/logout', (req, res) => {
  const authHeader = req.headers.authorization || '';
  if (authHeader.startsWith('Bearer ')) {
    adminSessionTokens.delete(authHeader.slice(7).trim());
  }
  return res.json({ success: true });
});

app.get('/api/admin/users', requireAdminAuth, async (_req, res) => {
  try {
    const state = await loadPublicState();
    const userMap = new Map<string, ServerSiteUserRecord>();

    const mergeCandidate = (cand: Partial<ServerSiteUserRecord> & { uid?: string }) => {
      const uid = typeof cand.uid === 'string' ? cand.uid.trim() : '';
      if (
        !uid ||
        uid === 'public_publisher' ||
        uid === 'guest_user' ||
        uid === 'guest_student' ||
        uid === 'anonymous' ||
        uid.startsWith('publisher_')
      ) {
        return;
      }
      const prev = userMap.get(uid);
      const email = normalizeEmailKey(cand.email) || normalizeEmailKey(prev?.email);
      const name =
        (typeof cand.name === 'string' && cand.name.trim()) ||
        prev?.name ||
        (email ? email.split('@')[0] : 'مستخدم');
      const photoURL =
        (typeof cand.photoURL === 'string' && !cand.photoURL.startsWith('blob:') && cand.photoURL) ||
        prev?.photoURL ||
        '';
      userMap.set(uid, {
        uid,
        email: email || undefined,
        name,
        photoURL: photoURL || undefined,
        role: cand.role || prev?.role || 'student',
        grade: cand.grade || prev?.grade || 'الصف الخامس الابتدائي',
        lastSeenAt: cand.lastSeenAt || prev?.lastSeenAt,
      });
    };

    for (const u of Object.values(state.users || {})) {
      if (u?.uid) mergeCandidate(u);
    }

    // Also include users stored in PostgreSQL if configured
    if (process.env.SQL_HOST) {
      try {
        const { db } = await import('./src/db/index.ts');
        const { users } = await import('./src/db/schema.ts');
        const rows = await db.select().from(users);
        for (const r of rows as any[]) {
          mergeCandidate({
            uid: r.id,
            email: r.email || undefined,
            name: r.displayName || undefined,
            photoURL: r.photoUrl || undefined,
            lastSeenAt: r.updatedAt ? new Date(r.updatedAt).toISOString() : undefined,
          });
        }
      } catch {
        // ignore if SQL unavailable
      }
    }

    // Also try Firebase Admin listUsers if runtime IAM permits
    try {
      const listRes = await adminAuth.listUsers(1000);
      for (const fbUser of listRes.users) {
        mergeCandidate({
          uid: fbUser.uid,
          email: fbUser.email || undefined,
          name: fbUser.displayName || (fbUser.email ? fbUser.email.split('@')[0] : undefined),
          photoURL: fbUser.photoURL || undefined,
          lastSeenAt: fbUser.metadata?.lastSignInTime || fbUser.metadata?.creationTime,
        });
      }
    } catch {
      // ignore if Application Default Credentials do not allow listUsers
    }

    // Discover any remaining real userIds from content/posts/comments
    const docs = await readAllPublicDocumentsOnServer(state);
    for (const d of docs) {
      if (d?.userId) mergeCandidate({ uid: d.userId, name: d.author });
    }
    for (const v of Object.values(state.videos || {}) as any[]) {
      if (v?.userId) mergeCandidate({ uid: v.userId, name: v.author, photoURL: v.authorPhoto });
    }
    for (const q of Object.values(state.quizzes || {}) as any[]) {
      if (q?.userId) mergeCandidate({ uid: q.userId, name: q.author });
    }
    for (const p of Object.values(state.posts || {}) as any[]) {
      if (p?.userId) mergeCandidate({ uid: p.userId, name: p.authorName, photoURL: p.authorPhoto, role: p.authorRole });
    }
    for (const c of Object.values(state.comments || {}) as any[]) {
      if (c?.userId) mergeCandidate({ uid: c.userId, name: c.userName, photoURL: c.userPhotoURL, role: c.role });
    }

    // Ensure any currently banned user/email also appears in list
    for (const [bUid, bRec] of Object.entries(state.bannedUsers || {})) {
      mergeCandidate({ uid: bUid, email: bRec?.email, name: bRec?.name });
    }

    const enriched = Array.from(userMap.values())
      .map((u) => {
        const banInfo = isUserOrEmailBanned(state, u.uid, u.email);
        return {
          ...u,
          isBanned: banInfo.banned,
          bannedAt: banInfo.bannedAt || null,
        };
      })
      .sort((a, b) => {
        if (a.isBanned !== b.isBanned) return a.isBanned ? -1 : 1;
        return (a.name || '').localeCompare(b.name || '', 'ar');
      });

    return res.json({ success: true, users: enriched });
  } catch (err: any) {
    console.error('Admin users list error:', err);
    return res.status(500).json({ error: 'Failed to load site users' });
  }
});

app.post('/api/admin/users/ban', requireAdminAuth, async (req, res) => {
  try {
    const userId = typeof req.body?.userId === 'string' ? req.body.userId.trim().slice(0, 128) : '';
    const email = normalizeEmailKey(req.body?.email);
    const name = typeof req.body?.name === 'string' ? req.body.name.trim().slice(0, 100) : '';
    if (!userId && !email) {
      return res.status(400).json({ error: 'userId or email is required' });
    }

    const state = await loadPublicState();
    const resolvedEmail =
      email ||
      normalizeEmailKey(state.users[userId]?.email) ||
      normalizeEmailKey(state.bannedUsers[userId]?.email);
    const record: ServerBanRecord = {
      uid: userId || undefined,
      email: resolvedEmail || undefined,
      name: name || state.users[userId]?.name || undefined,
      bannedAt: new Date().toISOString(),
    };
    if (userId) {
      state.bannedUsers[userId] = record;
    }
    if (resolvedEmail) {
      state.bannedEmails[resolvedEmail] = record;
      for (const u of Object.values(state.users || {})) {
        if (normalizeEmailKey(u?.email) === resolvedEmail && u?.uid) {
          state.bannedUsers[u.uid] = record;
        }
      }
    }
    await persistPublicState();
    broadcastPublicDocEvent({
      type: 'user_ban_updated',
      userId,
      email: resolvedEmail,
      banned: true,
      bannedAt: record.bannedAt,
    });
    return res.json({ success: true, banned: true, userId, email: resolvedEmail });
  } catch (err: any) {
    console.error('Admin ban user error:', err);
    return res.status(500).json({ error: 'Failed to ban user' });
  }
});

app.post('/api/admin/users/unban', requireAdminAuth, async (req, res) => {
  try {
    const userId = typeof req.body?.userId === 'string' ? req.body.userId.trim().slice(0, 128) : '';
    const email = normalizeEmailKey(req.body?.email);
    if (!userId && !email) {
      return res.status(400).json({ error: 'userId or email is required' });
    }

    const state = await loadPublicState();
    const resolvedEmail = email || normalizeEmailKey(state.bannedUsers[userId]?.email) || normalizeEmailKey(state.users[userId]?.email);

    if (userId) {
      delete state.bannedUsers[userId];
    }
    if (resolvedEmail) {
      delete state.bannedEmails[resolvedEmail];
      for (const [k, rec] of Object.entries(state.bannedUsers)) {
        if (normalizeEmailKey(rec?.email) === resolvedEmail) {
          delete state.bannedUsers[k];
        }
      }
    }
    for (const [eKey, rec] of Object.entries(state.bannedEmails)) {
      if (userId && rec?.uid === userId) {
        delete state.bannedEmails[eKey];
      }
    }

    await persistPublicState();
    broadcastPublicDocEvent({
      type: 'user_ban_updated',
      userId,
      email: resolvedEmail,
      banned: false,
    });
    return res.json({ success: true, banned: false, userId, email: resolvedEmail });
  } catch (err: any) {
    console.error('Admin unban user error:', err);
    return res.status(500).json({ error: 'Failed to unban user' });
  }
});

app.get('/api/admin/content', requireAdminAuth, async (_req, res) => {
  try {
    const state = await loadPublicState();
    const documents = await readAllPublicDocumentsOnServer(state);
    const videos = Object.values(state.videos || {})
      .filter((v: any) => v?.id && !isVideoDeletedInState(state, v.id, sanitizePublicDocId(v.id)))
      .sort(
        (a: any, b: any) =>
          new Date(b.updatedAt || b.createdAt || 0).getTime() -
          new Date(a.updatedAt || a.createdAt || 0).getTime()
      );
    const quizzes = Object.values(state.quizzes || {})
      .filter((q: any) => q?.id && !isQuizDeletedInState(state, q.id, sanitizePublicDocId(q.id)))
      .sort(
        (a: any, b: any) =>
          new Date(b.createdAt || 0).getTime() - new Date(a.createdAt || 0).getTime()
      );
    return res.json({ success: true, documents, videos, quizzes });
  } catch (err: any) {
    console.error('Admin content list error:', err);
    return res.status(500).json({ error: 'Failed to load site content' });
  }
});

app.delete('/api/admin/content/:kind/:id', requireAdminAuth, async (req, res) => {
  try {
    const kind = String(req.params.kind || '').trim();
    const rawId = typeof req.params.id === 'string' ? req.params.id.trim() : '';
    const safeId = sanitizePublicDocId(rawId);
    if (!rawId || !safeId || !['document', 'video', 'quiz'].includes(kind)) {
      return res.status(400).json({ error: 'Invalid content kind or id' });
    }

    const state = await loadPublicState();
    const now = Date.now();

    if (kind === 'document') {
      const dir = path.join(PUBLIC_DOCS_DIR, safeId);
      let docId = rawId;
      try {
        const rawMeta = await fs.readFile(path.join(dir, 'meta.json'), 'utf-8');
        const parsedMeta = JSON.parse(rawMeta);
        if (parsedMeta?.id) docId = parsedMeta.id;
      } catch {
        // ignore
      }
      await fs.rm(dir, { recursive: true, force: true }).catch(() => {});
      state.deletedDocuments[docId] = now;
      state.deletedDocuments[rawId] = now;
      state.deletedDocuments[safeId] = now;
      await persistPublicState();
      broadcastPublicDocEvent({ type: 'doc_deleted', docId });

      if (process.env.SQL_HOST) {
        try {
          const { db } = await import('./src/db/index.ts');
          const { documents } = await import('./src/db/schema.ts');
          const { eq } = await import('drizzle-orm');
          await db.delete(documents).where(eq(documents.id, rawId));
        } catch {
          // ignore
        }
      }
      return res.json({ success: true, kind, id: docId });
    }

    if (kind === 'video') {
      delete state.videos[rawId];
      state.deletedVideos[rawId] = now;
      state.deletedVideos[safeId] = now;
      await removeStoredVideoMedia(rawId);
      await persistPublicState();
      broadcastPublicDocEvent({ type: 'video_deleted', videoId: rawId });

      if (process.env.SQL_HOST) {
        try {
          const { db } = await import('./src/db/index.ts');
          const { videos } = await import('./src/db/schema.ts');
          const { eq } = await import('drizzle-orm');
          await db.delete(videos).where(eq(videos.id, rawId));
        } catch {
          // ignore
        }
      }
      return res.json({ success: true, kind, id: rawId });
    }

    // kind === 'quiz'
    delete state.quizzes[rawId];
    state.deletedQuizzes[rawId] = now;
    state.deletedQuizzes[safeId] = now;
    await persistPublicState();
    broadcastPublicDocEvent({ type: 'quiz_deleted', quizId: rawId });

    if (process.env.SQL_HOST) {
      try {
        const { db } = await import('./src/db/index.ts');
        const { quizzes } = await import('./src/db/schema.ts');
        const { eq } = await import('drizzle-orm');
        await db.delete(quizzes).where(eq(quizzes.id, rawId));
      } catch {
        // ignore
      }
    }
    return res.json({ success: true, kind, id: rawId });
  } catch (err: any) {
    console.error('Admin delete content error:', err);
    return res.status(500).json({ error: 'Failed to delete content' });
  }
});





// 10.5 Cross-Device Quick Notes Sync (Authenticated per-user notes per booklet)
app.get('/api/notes', requireAuth, async (req: AuthRequest, res) => {
  try {
    const uid = req.user!.uid;
    const docIdFilter = typeof req.query.docId === 'string' ? req.query.docId.trim() : '';
    const state = await loadPublicState();
    const notes = Object.values(state.quickNotes || {}).filter((n: any) => {
      if (!n || n.userId !== uid) return false;
      if (state.deletedQuickNotes?.[n.id]) return false;
      if (docIdFilter && n.docId !== docIdFilter) return false;
      return true;
    });
    notes.sort(
      (a: any, b: any) =>
        new Date(b.updatedAt || b.createdAt || 0).getTime() -
        new Date(a.updatedAt || a.createdAt || 0).getTime()
    );
    return res.json({
      success: true,
      notes,
      deletedNoteIds: Object.keys(state.deletedQuickNotes || {}),
    });
  } catch (err: any) {
    console.error('Get notes error:', err);
    return res.status(500).json({ error: 'Failed to load notes' });
  }
});

app.post('/api/notes', requireAuth, async (req: AuthRequest, res) => {
  try {
    const uid = req.user!.uid;
    const raw = req.body?.note || req.body || {};
    const id = sanitizePublicDocId(raw.id);
    const docId = typeof raw.docId === 'string' ? raw.docId.trim().slice(0, 128) : '';
    const content = typeof raw.content === 'string' ? raw.content.trim().slice(0, 5000) : '';
    if (!id || !docId || !content) {
      return res.status(400).json({ error: 'Invalid note payload' });
    }
    const state = await loadPublicState();
    if (isUserOrEmailBanned(state, uid, req.user!.email).banned) {
      return res.status(403).json({ error: 'User is banned', banned: true });
    }
    if (state.deletedQuickNotes?.[id]) {
      return res.json({ success: true, deleted: true });
    }
    const existing = state.quickNotes[id];
    if (existing && existing.userId && existing.userId !== uid) {
      return res.status(403).json({ error: 'Forbidden' });
    }
    const nowIso = new Date().toISOString();
    const savedNote = {
      id,
      userId: uid,
      docId,
      content,
      pageNumber: Number.isFinite(Number(raw.pageNumber)) ? Math.max(1, Number(raw.pageNumber)) : 1,
      color: typeof raw.color === 'string' ? raw.color.slice(0, 30) : 'amber',
      createdAt: typeof raw.createdAt === 'string' ? raw.createdAt.slice(0, 50) : existing?.createdAt || nowIso,
      updatedAt: typeof raw.updatedAt === 'string' ? raw.updatedAt.slice(0, 50) : nowIso,
    };
    state.quickNotes[id] = savedNote;
    await persistPublicState();
    broadcastPublicDocEvent({ type: 'note_sync', userId: uid, docId, note: savedNote });
    return res.json({ success: true, note: savedNote });
  } catch (err: any) {
    console.error('Save note error:', err);
    return res.status(500).json({ error: 'Failed to save note' });
  }
});

app.delete('/api/notes/:id', requireAuth, async (req: AuthRequest, res) => {
  try {
    const uid = req.user!.uid;
    const rawId = typeof req.params.id === 'string' ? req.params.id.trim() : '';
    const safeId = sanitizePublicDocId(rawId);
    if (!safeId) {
      return res.status(400).json({ error: 'Invalid note id' });
    }
    const state = await loadPublicState();
    if (isUserOrEmailBanned(state, uid, req.user!.email).banned) {
      return res.status(403).json({ error: 'User is banned', banned: true });
    }
    const existing = state.quickNotes[rawId] || state.quickNotes[safeId];
    if (existing && existing.userId && existing.userId !== uid) {
      return res.status(403).json({ error: 'Forbidden' });
    }
    const docId = existing?.docId || (typeof req.query.docId === 'string' ? req.query.docId : '');
    delete state.quickNotes[rawId];
    delete state.quickNotes[safeId];
    state.deletedQuickNotes[rawId] = Date.now();
    state.deletedQuickNotes[safeId] = Date.now();
    await persistPublicState();
    broadcastPublicDocEvent({ type: 'note_deleted', userId: uid, docId, noteId: rawId });
    return res.json({ success: true });
  } catch (err: any) {
    console.error('Delete note error:', err);
    return res.status(500).json({ error: 'Failed to delete note' });
  }
});

// 10.6 Cross-Device Per-User Sync State (Likes, Favorites, Subscriptions, Reminders, Study Progress)
function sanitizeIdArray(raw: unknown, maxLen = 5000): string[] {
  if (!Array.isArray(raw)) return [];
  const out: string[] = [];
  const seen = new Set<string>();
  for (const item of raw) {
    if (typeof item !== 'string') continue;
    const trimmed = item.trim().slice(0, 200);
    if (!trimmed || seen.has(trimmed)) continue;
    seen.add(trimmed);
    out.push(trimmed);
    if (out.length >= maxLen) break;
  }
  return out;
}

function sanitizeReminderItem(raw: any): any | null {
  if (!raw || typeof raw !== 'object' || typeof raw.id !== 'string' || !raw.id.trim()) return null;
  const id = raw.id.trim().slice(0, 128);
  return {
    id,
    subjectId: String(raw.subjectId || 'arabic').slice(0, 50),
    customSubjectName: raw.customSubjectName ? String(raw.customSubjectName).slice(0, 100) : undefined,
    title: String(raw.title || 'موعد مراجعة').slice(0, 200),
    targetDate: String(raw.targetDate || '').slice(0, 20),
    targetTime: String(raw.targetTime || '17:00').slice(0, 10),
    repeatType: ['once', 'daily', 'weekdays', 'custom'].includes(raw.repeatType) ? raw.repeatType : 'once',
    repeatDays: Array.isArray(raw.repeatDays) ? raw.repeatDays.slice(0, 7) : undefined,
    notes: raw.notes ? String(raw.notes).slice(0, 1000) : undefined,
    linkedDocId: raw.linkedDocId ? String(raw.linkedDocId).slice(0, 128) : undefined,
    linkedDocTitle: raw.linkedDocTitle ? String(raw.linkedDocTitle).slice(0, 200) : undefined,
    priority: ['normal', 'medium', 'high'].includes(raw.priority) ? raw.priority : 'medium',
    isActive: Boolean(raw.isActive),
    isCompleted: Boolean(raw.isCompleted),
    createdAt: typeof raw.createdAt === 'string' ? raw.createdAt.slice(0, 50) : new Date().toISOString(),
    updatedAt: typeof raw.updatedAt === 'string' ? raw.updatedAt.slice(0, 50) : new Date().toISOString(),
    lastTriggered: typeof raw.lastTriggered === 'string' ? raw.lastTriggered.slice(0, 50) : undefined,
  };
}

app.get('/api/user-state', requireAuth, async (req: AuthRequest, res) => {
  try {
    const uid = req.user!.uid;
    const state = await loadPublicState();
    const banStatus = isUserOrEmailBanned(state, uid, req.user!.email);
    if (banStatus.banned) {
      return res.status(403).json({ error: 'User is banned', banned: true, bannedAt: banStatus.bannedAt || null });
    }
    const userState = getOrInitUserSyncState(state, uid);
    const activeReminders = (userState.reminders || []).filter(
      (r: any) =>
        r?.id &&
        !state.deletedReminders?.[r.id] &&
        !(userState.deletedReminderIds || []).includes(r.id)
    );
    return res.json({
      success: true,
      userState: {
        ...userState,
        reminders: activeReminders,
      },
      subscriberCounts: computeSubscriberCounts(state),
    });
  } catch (err: any) {
    console.error('Get user state error:', err);
    return res.status(500).json({ error: 'Failed to load user state' });
  }
});

app.put('/api/user-state', requireAuth, async (req: AuthRequest, res) => {
  try {
    const uid = req.user!.uid;
    const state = await loadPublicState();
    const banStatus = isUserOrEmailBanned(state, uid, req.user!.email);
    if (banStatus.banned) {
      return res.status(403).json({ error: 'User is banned', banned: true, bannedAt: banStatus.bannedAt || null });
    }

    const userState = getOrInitUserSyncState(state, uid);
    const body = req.body || {};

    if (Array.isArray(body.likedVideoIds)) {
      userState.likedVideoIds = sanitizeIdArray(body.likedVideoIds);
    }
    if (Array.isArray(body.likedPostIds)) {
      userState.likedPostIds = sanitizeIdArray(body.likedPostIds);
    }
    if (Array.isArray(body.likedCommentIds)) {
      userState.likedCommentIds = sanitizeIdArray(body.likedCommentIds);
    }
    if (Array.isArray(body.favoriteDocIds)) {
      userState.favoriteDocIds = sanitizeIdArray(body.favoriteDocIds);
    }
    if (Array.isArray(body.subscribedPublisherKeys)) {
      userState.subscribedPublisherKeys = sanitizeIdArray(body.subscribedPublisherKeys);
    }
    if (Array.isArray(body.deletedReminderIds)) {
      const mergedDeleted = new Set<string>([
        ...(userState.deletedReminderIds || []),
        ...sanitizeIdArray(body.deletedReminderIds),
      ]);
      userState.deletedReminderIds = Array.from(mergedDeleted).slice(-2000);
    }

    const deletedRemSet = new Set<string>([
      ...(userState.deletedReminderIds || []),
      ...Object.keys(state.deletedReminders || {}),
    ]);

    if (Array.isArray(body.reminders)) {
      const map = new Map<string, any>();
      if (!body.replaceReminders) {
        for (const existingRem of userState.reminders || []) {
          if (existingRem?.id && !deletedRemSet.has(existingRem.id)) {
            map.set(existingRem.id, existingRem);
          }
        }
      }
      for (const rawRem of body.reminders.slice(0, 500)) {
        const cleanRem = sanitizeReminderItem(rawRem);
        if (!cleanRem || deletedRemSet.has(cleanRem.id)) continue;
        map.set(cleanRem.id, cleanRem);
      }
      userState.reminders = Array.from(map.values());
    } else if (deletedRemSet.size > 0) {
      userState.reminders = (userState.reminders || []).filter((r: any) => r?.id && !deletedRemSet.has(r.id));
    }

    if (body.studyProgress && typeof body.studyProgress === 'object' && Array.isArray(body.studyProgress.dailyProgress)) {
      const incomingUpdated = new Date(body.studyProgress.lastUpdated || 0).getTime();
      const existingUpdated = new Date(userState.studyProgress?.lastUpdated || 0).getTime();
      if (!userState.studyProgress || incomingUpdated >= existingUpdated) {
        userState.studyProgress = {
          weeklyGoalHours: Math.max(1, Math.min(168, Number(body.studyProgress.weeklyGoalHours) || 21)),
          dailyProgress: body.studyProgress.dailyProgress.slice(0, 7),
          subjectProgress:
            body.studyProgress.subjectProgress && typeof body.studyProgress.subjectProgress === 'object'
              ? body.studyProgress.subjectProgress
              : {},
          subjectSessions:
            body.studyProgress.subjectSessions && typeof body.studyProgress.subjectSessions === 'object'
              ? body.studyProgress.subjectSessions
              : {},
          lastUpdated: String(body.studyProgress.lastUpdated || new Date().toISOString()).slice(0, 50),
        };
      }
    }

    userState.updatedAt = new Date().toISOString();
    await persistPublicState();
    const subscriberCounts = computeSubscriberCounts(state);
    broadcastPublicDocEvent({
      type: 'user_state_updated',
      userId: uid,
      subscriberCounts,
    });
    return res.json({
      success: true,
      userState,
      subscriberCounts,
    });
  } catch (err: any) {
    console.error('Update user state error:', err);
    return res.status(500).json({ error: 'Failed to update user state' });
  }
});

app.post('/api/likes/toggle', requireAuth, async (req: AuthRequest, res) => {
  try {
    const uid = req.user!.uid;
    const state = await loadPublicState();
    const banStatus = isUserOrEmailBanned(state, uid, req.user!.email);
    if (banStatus.banned) {
      return res.status(403).json({ error: 'User is banned', banned: true, bannedAt: banStatus.bannedAt || null });
    }

    const targetType = String(req.body?.targetType || '').trim();
    const targetId = typeof req.body?.targetId === 'string' ? req.body.targetId.trim().slice(0, 128) : '';
    const desiredLiked = typeof req.body?.desiredLiked === 'boolean' ? req.body.desiredLiked : undefined;
    const baseCountHint = Number.isFinite(Number(req.body?.baseCount)) ? Math.max(0, Math.round(Number(req.body.baseCount))) : undefined;

    if (!targetId || !['video', 'post', 'comment'].includes(targetType)) {
      return res.status(400).json({ error: 'Invalid like toggle payload' });
    }

    const userState = getOrInitUserSyncState(state, uid);
    const listKey =
      targetType === 'video'
        ? 'likedVideoIds'
        : targetType === 'post'
        ? 'likedPostIds'
        : 'likedCommentIds';
    const currentList = [...(userState[listKey] || [])];
    const currentlyLiked = currentList.includes(targetId);
    const nextLiked = desiredLiked !== undefined ? desiredLiked : !currentlyLiked;
    const delta = nextLiked === currentlyLiked ? 0 : nextLiked ? 1 : -1;

    if (nextLiked && !currentlyLiked) {
      currentList.push(targetId);
    } else if (!nextLiked && currentlyLiked) {
      userState[listKey] = currentList.filter((id) => id !== targetId);
    }
    if (nextLiked && !currentlyLiked) {
      userState[listKey] = currentList.slice(-5000);
    }
    userState.updatedAt = new Date().toISOString();

    let nextLikesCount = baseCountHint !== undefined ? baseCountHint : 0;
    const nowIso = new Date().toISOString();

    if (targetType === 'video') {
      const video = state.videos[targetId];
      if (video) {
        nextLikesCount = Math.max(0, Math.round(Number(video.likesCount || 0)) + delta);
        video.likesCount = nextLikesCount;
        video.updatedAt = nowIso;
        broadcastPublicDocEvent({ type: 'video_updated', video });
      }
    } else if (targetType === 'post') {
      const post = state.posts[targetId];
      if (post) {
        nextLikesCount = Math.max(0, Math.round(Number(post.likesCount || 0)) + delta);
        post.likesCount = nextLikesCount;
        post.updatedAt = nowIso;
        broadcastPublicDocEvent({ type: 'post_updated', post });
      }
    } else if (targetType === 'comment') {
      const comment = state.comments[targetId];
      if (comment) {
        nextLikesCount = Math.max(0, Math.round(Number(comment.likesCount || 0)) + delta);
        comment.likesCount = nextLikesCount;
        broadcastPublicDocEvent({ type: 'comment_updated', comment });
      }
    }

    await persistPublicState();
    broadcastPublicDocEvent({
      type: 'user_state_updated',
      userId: uid,
    });

    return res.json({
      success: true,
      liked: nextLiked,
      likesCount: nextLikesCount,
      likedIds: userState[listKey],
    });
  } catch (err: any) {
    console.error('Toggle like error:', err);
    return res.status(500).json({ error: 'Failed to toggle like' });
  }
});

app.post('/api/subscriptions/toggle', requireAuth, async (req: AuthRequest, res) => {
  try {
    const uid = req.user!.uid;
    const state = await loadPublicState();
    const banStatus = isUserOrEmailBanned(state, uid, req.user!.email);
    if (banStatus.banned) {
      return res.status(403).json({ error: 'User is banned', banned: true, bannedAt: banStatus.bannedAt || null });
    }

    const publisherKey = typeof req.body?.publisherKey === 'string' ? req.body.publisherKey.trim().slice(0, 200) : '';
    const desiredSubscribed = typeof req.body?.desiredSubscribed === 'boolean' ? req.body.desiredSubscribed : undefined;
    if (!publisherKey) {
      return res.status(400).json({ error: 'publisherKey is required' });
    }

    const userState = getOrInitUserSyncState(state, uid);
    const current = [...(userState.subscribedPublisherKeys || [])];
    const currentlySubscribed = current.includes(publisherKey);
    const nextSubscribed = desiredSubscribed !== undefined ? desiredSubscribed : !currentlySubscribed;

    if (nextSubscribed && !currentlySubscribed) {
      userState.subscribedPublisherKeys = [...current, publisherKey].slice(-5000);
    } else if (!nextSubscribed && currentlySubscribed) {
      userState.subscribedPublisherKeys = current.filter((k) => k !== publisherKey);
    }
    userState.updatedAt = new Date().toISOString();

    await persistPublicState();
    const subscriberCounts = computeSubscriberCounts(state);
    broadcastPublicDocEvent({
      type: 'user_state_updated',
      userId: uid,
      subscriberCounts,
    });

    return res.json({
      success: true,
      subscribed: nextSubscribed,
      subscribersCount: subscriberCounts[publisherKey] || 0,
      subscribedPublisherKeys: userState.subscribedPublisherKeys,
      subscriberCounts,
    });
  } catch (err: any) {
    console.error('Toggle subscription error:', err);
    return res.status(500).json({ error: 'Failed to toggle subscription' });
  }
});

// 11. Background Web Push (VAPID) & Real-Time Call Pending Endpoints
const VAPID_KEYS_FILE = path.join(PUBLIC_DATA_ROOT, 'vapid-keys.json');
let cachedVapidKeys: { publicKey: string; privateKey: string } | null = null;
let vapidInitPromise: Promise<{ publicKey: string; privateKey: string } | null> | null = null;

async function getOrInitVapidKeys(): Promise<{ publicKey: string; privateKey: string } | null> {
  if (cachedVapidKeys) return cachedVapidKeys;
  if (vapidInitPromise) return vapidInitPromise;

  vapidInitPromise = (async () => {
    const envPub = process.env.VAPID_PUBLIC_KEY?.trim();
    const envPriv = process.env.VAPID_PRIVATE_KEY?.trim();
    const subject = process.env.VAPID_SUBJECT?.trim() || 'mailto:support@qalami-edu.app';

    if (envPub && envPriv) {
      cachedVapidKeys = { publicKey: envPub, privateKey: envPriv };
      webpush.setVapidDetails(subject, envPub, envPriv);
      return cachedVapidKeys;
    }

    try {
      await fs.mkdir(PUBLIC_DATA_ROOT, { recursive: true });
      const raw = await fs.readFile(VAPID_KEYS_FILE, 'utf-8');
      const parsed = JSON.parse(raw);
      if (parsed?.publicKey && parsed?.privateKey) {
        cachedVapidKeys = { publicKey: parsed.publicKey, privateKey: parsed.privateKey };
        webpush.setVapidDetails(subject, parsed.publicKey, parsed.privateKey);
        return cachedVapidKeys;
      }
    } catch {
      // generate fresh VAPID keypair
    }

    try {
      const generated = webpush.generateVAPIDKeys();
      cachedVapidKeys = generated;
      await fs.mkdir(PUBLIC_DATA_ROOT, { recursive: true });
      await fs.writeFile(VAPID_KEYS_FILE, JSON.stringify(generated), 'utf-8');
      webpush.setVapidDetails(subject, generated.publicKey, generated.privateKey);
      return cachedVapidKeys;
    } catch (err: any) {
      console.warn('Web Push VAPID init note:', err?.message);
      return null;
    }
  })();

  return vapidInitPromise;
}

app.get('/api/push/vapid-public-key', async (_req, res) => {
  const keys = await getOrInitVapidKeys();
  if (!keys?.publicKey) {
    return res.status(503).json({ error: 'Push service unavailable' });
  }
  return res.json({ success: true, publicKey: keys.publicKey });
});

app.post('/api/push/subscribe', requireAuth, async (req: AuthRequest, res) => {
  try {
    const uid = req.user!.uid;
    const sub = req.body?.subscription || req.body || {};
    const endpoint = typeof sub.endpoint === 'string' ? sub.endpoint.trim() : '';
    const p256dh = typeof sub.keys?.p256dh === 'string' ? sub.keys.p256dh.trim() : '';
    const authKey = typeof sub.keys?.auth === 'string' ? sub.keys.auth.trim() : '';
    if (!endpoint || !endpoint.startsWith('https://') || !p256dh || !authKey) {
      return res.status(400).json({ error: 'Invalid Web Push subscription' });
    }

    const state = await loadPublicState();
    const list = Array.isArray(state.pushSubscriptions[uid]) ? state.pushSubscriptions[uid] : [];
    const nextItem: StoredPushSubscription = {
      endpoint,
      keys: { p256dh, auth: authKey },
      deviceLabel: typeof req.body?.deviceLabel === 'string' ? req.body.deviceLabel.slice(0, 120) : undefined,
      updatedAt: new Date().toISOString(),
    };
    const filtered = list.filter((s) => s.endpoint !== endpoint).slice(-7);
    filtered.push(nextItem);
    state.pushSubscriptions[uid] = filtered;
    await persistPublicState();
    return res.json({ success: true, count: filtered.length });
  } catch (err: any) {
    console.warn('Push subscribe note:', err?.message);
    return res.status(500).json({ error: 'Failed to save push subscription' });
  }
});

app.post('/api/push/unsubscribe', requireAuth, async (req: AuthRequest, res) => {
  try {
    const uid = req.user!.uid;
    const endpoint = typeof req.body?.endpoint === 'string' ? req.body.endpoint.trim() : '';
    const state = await loadPublicState();
    if (state.pushSubscriptions[uid]) {
      if (endpoint) {
        state.pushSubscriptions[uid] = state.pushSubscriptions[uid].filter((s) => s.endpoint !== endpoint);
      } else {
        delete state.pushSubscriptions[uid];
      }
      await persistPublicState();
    }
    return res.json({ success: true });
  } catch (err: any) {
    console.warn('Push unsubscribe note:', err?.message);
    return res.json({ success: true });
  }
});

// AI Tutor Chat / Study Assistant endpoint
app.post('/api/ai-tutor', async (req, res) => {
  try {
    const isEn = req.body?.language === 'en';
    if (!process.env.GEMINI_API_KEY) {
      return res.status(503).json({
        error: isEn
          ? 'Smart AI Tutor service is currently unavailable (AI API key is not configured).'
          : 'خدمة المعلم الذكي غير مفعلة حالياً (مفتاح الذكاء الاصطناعي غير مضبوط).',
      });
    }

    const { 
      question = '', 
      docTitle, 
      subjectName, 
      pageNumber, 
      pageImage,
      chatHistory = [],
      attachments = [],
    } = req.body || {};

    const hasAttachments = Array.isArray(attachments) && attachments.length > 0;
    const effectiveQuestion = typeof question === 'string' && question.trim()
      ? question.trim()
      : hasAttachments
        ? (isEn
            ? 'Explain these attached materials and help me solve and understand them step by step.'
            : 'اشرح لي المرفقات المرسلة وساعدني في فهمها وحلها خطوة بخطوة.')
        : '';

    if (!effectiveQuestion) {
      return res.status(400).json({
        error: isEn ? 'Please write your question or attach a file first' : 'يرجى كتابة سؤالك أو إرفاق ملف أولاً',
      });
    }

    const systemInstruction = isEn
      ? `You are the "Smart AI Tutor" on Qalami Educational Platform.
Your mission:
- Help students understand school lessons across all subjects (Arabic, Social Studies, Islamic Studies, Science, Math, Connect, Connect Plus, and ICT).
- Provide clear, friendly, educational, and well-structured explanations tailored to young students.
- Encourage the student and provide relatable examples.
- When explaining exam questions, grammar, or math problems, explain step by step with clear reasoning.
- If the student sends an image of a study page, exam, file, or video, read it carefully and help them solve and understand it.
- Reply in clear, natural, encouraging English.`
      : `أنت «المعلم الذكي» لطلاب الصف الخامس الابتدائي في مصر.
مهمتك:
- مساعدة الطالب في فهم دروس ومذكرات الصف الخامس (اللغة العربية، الدراسات الاجتماعية، التربية الدينية، العلوم Science، الرياضيات Math، Connect، Connect Plus، وتكنولوجيا المعلومات ICT).
- تقديم إجابات واضحة، تعليمية، ومبسطة تناسب سن وفهم طالب الصف الخامس (بطول متوسط واضح ومباشر).
- تشجيع الطالب وتقديم أمثلة واقعية.
- عند شرح أسئلة الامتحانات أو النحو أو حل المسائل، اشرح خطوة بخطوة مع التعليل.
- إذا أرسل الطالب صورة لصفحة المذكرة أو الامتحان أو أرفق ملفاً أو فيديو، اقرأه بدقة وساعده في حله وفهمه.
- التحدث باللغة العربية الفصحى البسيطة والمحببة للأطفال.`;

    // Context metadata
    let contextText = isEn
      ? `[Current Study Context]\nBooklet/Book: ${docTitle || 'Study Document'}\nSubject: ${subjectName || 'General'}\nCurrent Page: ${pageNumber || 1}\n\n`
      : `[سياق المذاكرة الحالي]\nالمذكرة/الكتاب: ${docTitle || 'مذكرة الصف الخامس'}\nالمادة: ${subjectName || 'عام'}\nرقم الصفحة المعروضة: ${pageNumber || 1}\n\n`;

    // If chat history is provided, include brief history for conversational continuity
    if (Array.isArray(chatHistory) && chatHistory.length > 0) {
      contextText += isEn ? `[Previous Conversation]\n` : `[سياق المحادثة السابقة]\n`;
      chatHistory.slice(-4).forEach((msg: any) => {
        const speaker = isEn ? (msg.role === 'user' ? 'Student' : 'Tutor') : (msg.role === 'user' ? 'الطالب' : 'المعلم');
        contextText += `${speaker}: ${msg.text}\n`;
      });
      contextText += `\n`;
    }

    contextText += isEn ? `Student Question: ${effectiveQuestion}` : `سؤال الطالب الحالي: ${effectiveQuestion}`;

    const parts: any[] = [];

    // Multimodal page image
    if (pageImage && typeof pageImage === 'string' && pageImage.startsWith('data:image/')) {
      const match = pageImage.match(/^data:(image\/[a-zA-Z0-9.+_-]+);base64,(.+)$/);
      if (match) {
        parts.push({
          inlineData: {
            mimeType: match[1],
            data: match[2],
          },
        });
      }
    }

    // Process additional student attachments (+ button: images, videos, documents, audio, links)
    let attachmentsContext = '';
    if (hasAttachments) {
      for (const att of attachments) {
        if (att.dataUrl && typeof att.dataUrl === 'string' && att.dataUrl.startsWith('data:image/')) {
          const match = att.dataUrl.match(/^data:(image\/[a-zA-Z0-9.+_-]+);base64,(.+)$/);
          if (match) {
            parts.push({
              inlineData: {
                mimeType: match[1],
                data: match[2],
              },
            });
            attachmentsContext += `\n[Student attached image: "${att.name || 'Homework image'}"]`;
          }
        } else {
          attachmentsContext += `\n[Student attachment: type (${att.type || 'file'}) - name: "${att.name || 'attachment'}"${att.textContent ? ` - content: "${String(att.textContent).slice(0, 3000)}"` : ''}${att.url ? ` - link: ${att.url}` : ''}]`;
        }
      }
    }

    const fullPrompt = `${contextText}${attachmentsContext ? `\n\nStudent attachments:${attachmentsContext}` : ''}`;
    parts.push({ text: fullPrompt });

    // AI Model: gemini-4-hydrogen primary with automatic retry + gemini-3.1-flash-lite fallback on demand spikes
    const tutorSystemInstruction =
      systemInstruction +
      (isEn
        ? '\nBe an encouraging teacher who makes studying enjoyable. Explain questions, problems, and attachments thoroughly in clear, simple steps.'
        : '\nأنت معلم متميز يحبب الطالب في المذاكرة. عندما يرسل الطالب سؤالاً أو يرفق صورة، أو مسألة، أو فيديو، أو ملف، اشرحها بتفصيل وافٍ وخطوات واضحة وبسيطة، وحل أي سؤال أو تمرين بالسبب وبأسلوب محفز وممتع.');

    const response = await generateContentWithResilience({
      contents: { parts },
      systemInstruction: tutorSystemInstruction,
    });

    const reply =
      response.text ||
      (isEn
        ? 'Sorry, I could not generate an answer. Please try rephrasing your question.'
        : 'عذراً، لم أتمكن من استخراج الإجابة. يرجى تكرار السؤال أو صياغته بشكل أوضح.');

    return res.json({ reply });
  } catch (error: any) {
    const status = getAiErrorStatus(error);
    const isBusy = status === 503 || status === 429;
    if (isBusy) {
      console.warn(`AI Tutor temporary overload (${status}): ${error?.message || 'UNAVAILABLE'}`);
    } else {
      console.error('AI Tutor API error:', error);
    }
    const isEn = req.body?.language === 'en';
    return res.status(isBusy ? status : 500).json({
      error: isBusy
        ? (isEn
            ? 'The AI Tutor is experiencing temporary high demand right now. Please tap Retry in a few seconds.'
            : 'المعلم الذكي يشهد ضغطاً مؤقتاً الآن. يرجى الضغط على «إعادة المحاولة» بعد لحظات.')
        : (isEn
            ? 'An error occurred while contacting the AI Tutor. Please try again.'
            : 'حدث خطأ أثناء التواصل مع المعلم الذكي. يرجى المحاولة مرة أخرى.'),
      retryable: isBusy,
      details: error?.message || 'Server error',
    });
  }
});

const TRANSLATION_LANGUAGE_LABELS: Record<string, string> = {
  ar: 'Arabic',
  en: 'English',
  fr: 'French',
  de: 'German',
  es: 'Spanish',
  it: 'Italian',
  tr: 'Turkish',
  ru: 'Russian',
  zh: 'Chinese (Simplified)',
  ja: 'Japanese',
  ko: 'Korean',
  pt: 'Portuguese',
};

// Instant Google-Translate-style endpoint for Study Documents
app.post('/api/translate', async (req, res) => {
  const isEn = req.body?.uiLanguage === 'en';
  try {
    if (!process.env.GEMINI_API_KEY) {
      return res.status(503).json({
        error: isEn
          ? 'Translation service is currently unavailable (AI API key is not configured).'
          : 'خدمة الترجمة غير مفعلة حالياً (مفتاح الذكاء الاصطناعي غير مضبوط).',
      });
    }

    const rawText = typeof req.body?.text === 'string' ? req.body.text : '';
    const trimmedText = rawText.trim();
    if (!trimmedText) {
      return res.status(400).json({
        error: isEn ? 'Please enter text to translate.' : 'يرجى كتابة النص المراد ترجمته أولاً.',
      });
    }

    if (trimmedText.length > 5000) {
      return res.status(400).json({
        error: isEn
          ? 'Text exceeds the 5,000-character limit.'
          : 'النص يتجاوز الحد الأقصى المسموح (5000 حرف).',
      });
    }

    const sourceLangRaw = typeof req.body?.sourceLang === 'string' ? req.body.sourceLang.trim().toLowerCase() : 'auto';
    const targetLangRaw = typeof req.body?.targetLang === 'string' ? req.body.targetLang.trim().toLowerCase() : '';

    const sourceLang = sourceLangRaw === 'auto' || TRANSLATION_LANGUAGE_LABELS[sourceLangRaw] ? sourceLangRaw : 'auto';
    const targetLang = TRANSLATION_LANGUAGE_LABELS[targetLangRaw] ? targetLangRaw : '';

    if (!targetLang) {
      return res.status(400).json({
        error: isEn ? 'Please select a valid target language.' : 'يرجى اختيار اللغة المطلوب الترجمة إليها.',
      });
    }

    if (sourceLang !== 'auto' && sourceLang === targetLang) {
      return res.json({
        translatedText: rawText,
        detectedSourceLang: sourceLang,
        pronunciation: '',
      });
    }

    const targetName = TRANSLATION_LANGUAGE_LABELS[targetLang];
    const sourceInstruction =
      sourceLang === 'auto'
        ? 'Automatically detect the source language of the input text.'
        : `The source language is ${TRANSLATION_LANGUAGE_LABELS[sourceLang]} (code: ${sourceLang}).`;

    const systemInstruction = `You are a fast, precise, Google Translate-grade educational translator.
${sourceInstruction}
Translate the user's text accurately into ${targetName} (code: ${targetLang}).
Rules:
- Put ONLY the accurate, natural translation inside "translatedText". Never add preambles, commentary, notes, or labels inside "translatedText".
- Preserve line breaks, bullet points, numbers, and punctuation accurately.
- Set "detectedSourceLang" to the ISO 639-1 language code of the input text (e.g., "ar", "en", "fr", "de", "es", "it", "tr", "ru", "zh", "ja", "ko", "pt").
- If the input is a short word or phrase (up to 6 words) and translating into a foreign language or non-Latin script, provide a concise phonetic reading in "pronunciation"; otherwise leave "pronunciation" as an empty string "".`;

    const response = await generateContentWithResilience({
      contents: `Text to translate:\n${rawText}`,
      systemInstruction,
      responseMimeType: 'application/json',
      responseSchema: {
        type: Type.OBJECT,
        properties: {
          translatedText: { type: Type.STRING },
          detectedSourceLang: { type: Type.STRING },
          pronunciation: { type: Type.STRING },
        },
        required: ['translatedText', 'detectedSourceLang'],
      },
    });

    const rawOutput = String(response?.text || '').trim();
    let parsed: { translatedText?: string; detectedSourceLang?: string; pronunciation?: string } = {};

    try {
      const cleaned = rawOutput.replace(/^```json\s*/i, '').replace(/```\s*$/i, '').trim();
      parsed = JSON.parse(cleaned);
    } catch {
      parsed = {
        translatedText: rawOutput,
        detectedSourceLang: sourceLang === 'auto' ? '' : sourceLang,
        pronunciation: '',
      };
    }

    const translatedText = typeof parsed.translatedText === 'string' && parsed.translatedText.trim()
      ? parsed.translatedText
      : rawOutput;

    if (!translatedText) {
      return res.status(502).json({
        error: isEn
          ? 'Could not produce a translation. Please try again.'
          : 'تعذر إتمام الترجمة حالياً. يرجى المحاولة مرة أخرى.',
      });
    }

    const detected =
      typeof parsed.detectedSourceLang === 'string' && parsed.detectedSourceLang.trim()
        ? parsed.detectedSourceLang.trim().toLowerCase().slice(0, 8)
        : sourceLang === 'auto'
          ? ''
          : sourceLang;

    return res.json({
      translatedText,
      detectedSourceLang: detected,
      pronunciation: typeof parsed.pronunciation === 'string' ? parsed.pronunciation.trim() : '',
    });
  } catch (error: any) {
    const status = getAiErrorStatus(error);
    const isBusy = status === 503 || status === 429;
    if (isBusy) {
      console.warn(`Translation temporary overload (${status}): ${error?.message || 'UNAVAILABLE'}`);
    } else {
      console.error('Translation API error:', error);
    }
    return res.status(isBusy ? status : 500).json({
      error: isBusy
        ? (isEn
            ? 'The translation service is busy right now. Please try again in a few seconds.'
            : 'خدمة الترجمة تشهد ضغطاً مؤقتاً الآن. يرجى المحاولة بعد لحظات.')
        : (isEn
            ? 'An error occurred while translating. Please try again.'
            : 'حدث خطأ أثناء الترجمة. يرجى المحاولة مرة أخرى.'),
      retryable: isBusy,
    });
  }
});

const ALLOWED_TTS_VOICES = new Set(['Zephyr', 'Kore', 'Puck', 'Charon', 'Fenrir']);

function extractInlineAudioBase64(ttsResponse: any): string | null {
  const candidates = Array.isArray(ttsResponse?.candidates) ? ttsResponse.candidates : [];
  for (const candidate of candidates) {
    const parts = Array.isArray(candidate?.content?.parts) ? candidate.content.parts : [];
    for (const part of parts) {
      if (part?.inlineData?.data && typeof part.inlineData.data === 'string') {
        return part.inlineData.data;
      }
    }
  }
  return null;
}

async function synthesizeEasySpeechAudio(
  rawText: string,
  isEn: boolean,
  requestedVoiceName?: string
): Promise<{ audioBase64: string | null; errorDetail?: string }> {
  const speechScript = String(rawText || '')
    .replace(/[*_#`~[\]]/g, ' ')
    .replace(/\s+/g, ' ')
    .trim()
    .slice(0, 1400);
  if (!speechScript) return { audioBase64: null, errorDetail: 'empty_script' };

  const primaryVoice =
    requestedVoiceName && ALLOWED_TTS_VOICES.has(requestedVoiceName)
      ? requestedVoiceName
      : 'Zephyr';

  const attempts: Array<{
    model: string;
    voiceName: string;
    withStyle: boolean;
    delayMs: number;
  }> = [
    { model: 'gemini-3.8-flash-lite-tts', voiceName: primaryVoice, withStyle: false, delayMs: 0 },
    { model: 'gemini-3.8-flash-lite-tts', voiceName: 'Kore', withStyle: true, delayMs: 250 },
    { model: 'gemini-3.8-flash-tts', voiceName: primaryVoice, withStyle: false, delayMs: 400 },
  ];

  const diagnostics: string[] = [];

  for (const step of attempts) {
    if (step.delayMs > 0) {
      await sleepWithJitter(step.delayMs);
    }
    try {
      const part: any = step.withStyle
        ? {
            text: speechScript,
            speechMetadata: {
              style: isEn
                ? 'Warm, gentle, unhurried, and crystal-clear tutor speaking simply and encouragingly to a student'
                : 'Warm, gentle, unhurried, and crystal-clear Arabic tutor speaking simply and encouragingly to a student',
            },
          }
        : { text: speechScript };

      const ttsResponse = await getTtsAiClient().models.generateContent({
        model: step.model,
        contents: [
          {
            role: 'user',
            parts: [part],
          },
        ],
        config: {
          responseModalities: [Modality.AUDIO],
          speechConfig: {
            voiceConfig: {
              prebuiltVoiceConfig: { voiceName: step.voiceName },
            },
          },
        },
      });

      const audioBase64 = extractInlineAudioBase64(ttsResponse);
      if (audioBase64) return { audioBase64 };
      const info = JSON.stringify(
        (ttsResponse?.candidates || []).map((c: any) => ({
          finishReason: c?.finishReason,
          partKeys: (c?.content?.parts || []).map((p: any) => Object.keys(p || {})),
        }))
      );
      diagnostics.push(`${step.model}:empty:${info}`);
      console.warn(
        `Gemini TTS empty audio (${step.model}, voice=${step.voiceName}, style=${step.withStyle}):`,
        info
      );
    } catch (ttsErr: any) {
      const status = ttsErr?.status || ttsErr?.code || 'unknown';
      const msg = String(ttsErr?.message || ttsErr).slice(0, 220);
      diagnostics.push(`${step.model}:${status}:${msg}`);
      console.warn(
        `Gemini TTS attempt failed (${step.model}, voice=${step.voiceName}, style=${step.withStyle}, status=${status}):`,
        msg
      );
    }
  }
  return { audioBase64: null, errorDetail: diagnostics.join(' | ') };
}

// AI Audio Explanation endpoint: Generates superior pedagogical explanation + real WAV audio
app.post('/api/ai-explain-page', async (req, res) => {
  try {
    const isEn = req.body?.language === 'en';
    if (!process.env.GEMINI_API_KEY) {
      return res.status(503).json({
        error: isEn
          ? 'Smart Voice Explanation is currently unavailable (AI API key is not configured).'
          : 'خدمة الشرح الذكي غير مفعلة حالياً (مفتاح الذكاء الاصطناعي غير مضبوط).',
      });
    }

    const { docTitle, pageNumber, totalPages, subjectName, grade, pageImageUrl } = req.body || {};

    const promptText = isEn
      ? `You are the "Distinguished Voice Teacher" expert in teaching ${grade || 'Primary School'} "${subjectName || 'Subject'}".
You are viewing page (${pageNumber || 1} of ${totalPages || 1}) from "${docTitle || 'Study Booklet'}".

Your task is to EXPLAIN this page clearly and engagingly in English (not merely reading text aloud):
1. Warm Greeting & Overview: Start with an encouraging greeting and introduce the main topic of the page.
2. Clear Concept Breakdown: Explain core ideas and rules simply using real-life examples.
3. Reasoning ("Why & How"): Explain how rules or formulas work rather than just reciting them.
4. Step-by-Step Exercise Help: If there are questions or exercises on the page, walk through how to solve them with clear reasoning.
5. Golden Study Tip: End with one practical, memorable takeaway tip for exams.

Remember: Teach and clarify like a supportive private tutor!`
      : `أنت «المعلم الذكي المتميز» الخبير في تدريس مناهج ${grade || 'المرحلة الابتدائية'} لمادة "${subjectName || 'الدراسية'}".
أمامك الصفحة رقم (${pageNumber || 1} من ${totalPages || 1}) من "${docTitle || 'المذكرة التعليمية'}".

المطلوب منك «شرح» هذه الصفحة شرحاً تعليمياً ممتعاً وتوضيح المفاهيم وليس مجرد قراءة نصية للكلمات المكتوبة:
1. الترحيب والتمهيد: ابدأ بترحيب تشجيعي لطيف بأسلوب المعلم المفضل للطلاب، وعرف الطالب بفكرة وموضوع الصفحة.
2. شرح الفكرة والمفاهيم بعمق وتبسيط: اشرح المفاهيم والمعاني العلمية أو اللغوية بأسلوبك التربوي الرائع، مع ضرب أمثلة من واقع حياة الطالب لتثبيت الفهم.
3. التوضيح والتعليل: وضح «لماذا وكيف» تم الوصول لهذه القواعد أو القوانين، ولا تكتفِ بسرد الكلام.
4. حل التمارين والمسائل خطوة بخطوة: إذا كانت هناك تدريبات أو مسائل أو أسئلة في الصفحة، اشرح طريقة الحل النموذجية مع ذكر السبب وراء كل خطوة.
5. نصيحة المعلم الذهبية: اختم بنصيحة ذكية وسريعة تساعد الطالب على تذكر الفكرة وحل أي امتحان بسهولة.

تذكر دائماً: اشرح ووضح وبسط، ولا تقرأ الكلام المكتوب فقط، بل علمه وفهمه كما يفعل المعلم الخصوصي في البيت!`;

    let requestContents: any = promptText;
    if (pageImageUrl && typeof pageImageUrl === 'string' && pageImageUrl.startsWith('data:image/')) {
      const match = pageImageUrl.match(/^data:(image\/[a-zA-Z0-9.+_-]+);base64,(.+)$/);
      if (match) {
        requestContents = {
          parts: [
            {
              inlineData: {
                mimeType: match[1],
                data: match[2],
              },
            },
            {
              text: promptText,
            },
          ],
        };
      }
    }

    // 1. Generate high-quality explanation using gemini-4-hydrogen with retry & fallback
    const response = await generateContentWithResilience({
      contents: requestContents,
      systemInstruction: isEn
        ? 'You are the Smart Voice Teacher on Qalami Educational Platform. Deliver an engaging, clear, focused educational explanation in English (under 300 words).'
        : 'أنت المعلم الصوتي المتميز في منصة قلمي التعليمية. تشرح الدروس بأعلى جودة وإتقان وبأسلوب محفز وممتع للطلاب في شرح مركز وواضح لا يتجاوز 300 كلمة.',
    });

    const explanation =
      response.text ||
      (isEn
        ? 'Welcome! On this page, we review the lesson and learn its core concepts step by step.'
        : 'أهلاً بك يا بطل! في هذه الصفحة نستعرض الدرس ونتعلم مفاهيمه الأساسية خطوة بخطوة.');

    // 2. Synthesize Real Audio (WAV) using gemini-3.8-flash-lite-tts with retry
    const ttsResult = await synthesizeEasySpeechAudio(
      explanation.slice(0, 1600),
      isEn,
      typeof req.body?.voiceName === 'string' ? req.body.voiceName : 'Kore'
    );

    return res.json({ 
      explanation,
      audioBase64: ttsResult.audioBase64,
      audioMimeType: ttsResult.audioBase64 ? 'audio/wav' : null,
    });
  } catch (error: any) {
    const status = getAiErrorStatus(error);
    const isBusy = status === 503 || status === 429;
    if (isBusy) {
      console.warn(`AI Explain Page temporary overload (${status}): ${error?.message || 'UNAVAILABLE'}`);
    } else {
      console.error('AI Explain Page API error:', error);
    }
    const isEn = req.body?.language === 'en';
    return res.status(isBusy ? status : 500).json({
      error: isBusy
        ? (isEn
            ? 'The Smart Voice Teacher is experiencing temporary high demand. Please retry in a few seconds.'
            : 'المعلم الصوتي يشهد ضغطاً مؤقتاً الآن. يرجى الضغط على «إعادة المحاولة» بعد لحظات.')
        : (isEn
            ? 'Unable to generate voice explanation right now. Please try again.'
            : 'تعذر توليد الشرح الصوتي حالياً. يرجى المحاولة مرة أخرى.'),
      retryable: isBusy,
      details: error?.message || 'Server error',
    });
  }
});

// Interactive Voice Chat endpoint (used with browser Web Speech API while browsing booklet pages)
app.post('/api/ai-voice-chat', async (req, res) => {
  try {
    const {
      question,
      docTitle,
      subjectName,
      grade,
      pageNumber,
      totalPages,
      pageImage,
      chatHistory,
      language,
      speechLang,
      voiceName,
    } = req.body || {};

    const isEn = language === 'en' || speechLang === 'en-US';
    if (!process.env.GEMINI_API_KEY) {
      return res.status(503).json({
        error: isEn
          ? 'Voice AI is currently unavailable (AI API key is not configured).'
          : 'المحادثة الصوتية غير مفعلة حالياً (مفتاح الذكاء الاصطناعي غير مضبوط).',
      });
    }

    const q = typeof question === 'string' ? question.trim() : '';
    if (!q) {
      return res.status(400).json({
        error: isEn ? 'Please speak or type a question.' : 'يرجى التحدث أو كتابة سؤالك أولاً.',
      });
    }

    const systemInstruction = isEn
      ? `You are "Qalami Voice Teacher" helping a ${grade || 'Primary 5'} student in "${subjectName || 'Study'}" while they browse the booklet "${docTitle || 'Study Booklet'}" (currently viewing page ${pageNumber || 1} of ${totalPages || 1}).
Rules for super easy, pleasant spoken voice responses:
- Use very simple, everyday, encouraging English and short natural sentences that are effortless to understand by ear.
- Keep answers concise (2 to 4 clear sentences), breaking down tricky words or math steps gently.
- Never use markdown symbols (*, #, **, \`\`\`, bullet points) because your text will be spoken out loud.
- Inspect the attached page image carefully whenever the student asks about the current page, exercises, definitions, or problems.`
      : `أنت «المعلم الذكي الصوتي» على منصة قلمي التعليمية، وتساعد طالب ${grade || 'الصف الخامس الابتدائي'} في مادة "${subjectName || 'الدراسية'}" أثناء تصفحه لمذكرة "${docTitle || 'المذكرة'}" (يعرض الآن صفحة ${pageNumber || 1} من ${totalPages || 1}).
قواعد الصوت السهل والواضح:
- تكلم بكلمات بسيطة جداً ومباشرة وقريبة من فهم الطالب، وبأسلوب مصري/عربي ميسر ومحبب بعيداً عن التعقيد أو المصطلحات الصعبة.
- اجعل إجابتك في ٢ إلى ٤ جمل قصيرة وسلسة ومريحة للأذن أثناء الاستماع، واشرح الفكرة خطوة بخطوة ببساطة.
- ممنوع تماماً استخدام أي رموز تنسيق مثل النجوم أو الهاشتاج أو الأقواس البرمجية أو النقاط المرقمة المعقدة لأن النص سيُنطق بالصوت.
- انظر في صورة الصفحة المرفقة بدقة عندما يسألك الطالب عن محتوى الصفحة أو تدريباتها أو مسألة فيها.`;

    let contextPrompt = isEn
      ? `[Active Page: ${pageNumber || 1}/${totalPages || 1} | Booklet: ${docTitle || 'Study Booklet'} | Subject: ${subjectName || 'General'}]\n`
      : `[الصفحة الحالية: ${pageNumber || 1} من ${totalPages || 1} | المذكرة: ${docTitle || 'المذكرة'} | المادة: ${subjectName || 'عام'}]\n`;

    if (Array.isArray(chatHistory) && chatHistory.length > 0) {
      contextPrompt += isEn ? `[Recent voice chat]\n` : `[الحوار الصوتي السابق]\n`;
      chatHistory.slice(-4).forEach((m: any) => {
        const who = isEn ? (m.role === 'user' ? 'Student' : 'Teacher') : (m.role === 'user' ? 'الطالب' : 'المعلم');
        contextPrompt += `${who}: ${String(m.text || '')}\n`;
      });
      contextPrompt += '\n';
    }

    contextPrompt += isEn ? `Student question (spoken): ${q}` : `سؤال الطالب (بالصوت): ${q}`;

    const parts: any[] = [];
    if (pageImage && typeof pageImage === 'string' && pageImage.startsWith('data:image/')) {
      const match = pageImage.match(/^data:(image\/[a-zA-Z0-9.+_-]+);base64,(.+)$/);
      if (match) {
        parts.push({
          inlineData: {
            mimeType: match[1],
            data: match[2],
          },
        });
      }
    }
    parts.push({ text: contextPrompt });

    const response = await generateContentWithResilience({
      contents: { parts },
      systemInstruction,
    });

    const rawReply =
      response.text ||
      (isEn
        ? 'I heard your question! Let me explain this part in a very simple way.'
        : 'سمعت سؤالك كويس! خليني أشرحلك النقطة دي بأبسط طريقة.');

    const cleanReply = rawReply
      .replace(/[*_#`~[\]]/g, ' ')
      .replace(/\s+/g, ' ')
      .trim();

    const ttsResult = await synthesizeEasySpeechAudio(
      cleanReply.slice(0, 1200),
      isEn,
      typeof voiceName === 'string' ? voiceName : 'Zephyr'
    );

    return res.json({
      reply: cleanReply,
      audioBase64: ttsResult.audioBase64,
      audioMimeType: ttsResult.audioBase64 ? 'audio/wav' : null,
    });
  } catch (error: any) {
    const status = getAiErrorStatus(error);
    const isBusy = status === 503 || status === 429;
    const isEn = req.body?.language === 'en';
    if (isBusy) {
      console.warn(`Voice Chat temporary overload (${status})`);
    } else {
      console.error('Voice Chat API error:', error);
    }
    return res.status(isBusy ? status : 500).json({
      error: isBusy
        ? (isEn
            ? 'The AI Tutor is busy right now. Please ask again in a moment.'
            : 'المعلم الذكي مشغول قليلاً الآن. يرجى تكرار السؤال بعد لحظات.')
        : (isEn
            ? 'Could not process your voice question. Please try again.'
            : 'تعذر معالجة سؤالك الصوتي حالياً. يرجى المحاولة مرة أخرى.'),
      retryable: isBusy,
    });
  }
});

// Prevent unmatched /api/* endpoints from falling through to HTML SPA fallback
app.all('/api/*', (_req, res) => {
  res.status(404).json({ error: 'API endpoint not found' });
});

// Vite Middleware for development
if (process.env.NODE_ENV !== 'production') {
  const { createServer: createViteServer } = await import('vite');
  const vite = await createViteServer({
    plugins: [
      {
        name: 'disable-vite-client-websocket',
        enforce: 'post',
        transform(code, id) {
          const normalizedId = id.replace(/\\/g, '/');
          if (
            normalizedId.endsWith('/vite/dist/client/client.mjs') ||
            normalizedId.endsWith('/@vite/client')
          ) {
            return {
              code: code
                .replace(
                  'transport.connect(createHMRHandler(handleMessage));',
                  '// Vite HMR WebSocket disabled'
                )
                .replace(
                  'setupForwardConsoleHandler(transport, forwardConsole);',
                  '// Forward console disabled'
                ),
              map: null,
            };
          }
        },
      },
    ],
    server: {
      middlewareMode: true,
      hmr: false,
      ws: false,
      watch: null,
    },
    appType: 'spa',
  });
  app.use(vite.middlewares);
} else {
  // Serve static files in production
  app.use(express.static(path.join(__dirname, 'dist')));
  app.get('*', (_req, res) => {
    res.sendFile(path.join(__dirname, 'dist', 'index.html'));
  });
}

const server = http.createServer(app);
const wss = new WebSocketServer({ noServer: true });

server.on('upgrade', (request, socket, head) => {
  const reqUrl = request.url || '/';
  const pathname = reqUrl.split('?')[0];
  if (pathname === '/api/ai-live') {
    wss.handleUpgrade(request, socket, head, (wsClient) => {
      wss.emit('connection', wsClient, request);
    });
    return;
  }
  socket.destroy();
});

wss.on('connection', (clientWs: WebSocket) => {
  let liveSession: any = null;
  let isClosed = false;
  let isConnecting = false;
  let lastVideoSentAt = 0;
  let pendingVideoTimer: ReturnType<typeof setTimeout> | null = null;
  let pendingVideoPayload: { data: string; pageNumber?: number; totalPages?: number } | null = null;
  let currentLanguage: 'ar' | 'en' = 'ar';

  const sendToClient = (payload: Record<string, any>) => {
    if (!isClosed && clientWs.readyState === WebSocket.OPEN) {
      try {
        clientWs.send(JSON.stringify(payload));
      } catch (err) {
        console.warn('Live WS send error:', err);
      }
    }
  };

  const flushVideoFrame = (data: string) => {
    if (!liveSession || isClosed) return;
    try {
      liveSession.sendRealtimeInput({
        video: {
          data,
          mimeType: 'image/jpeg',
        },
      });
      lastVideoSentAt = Date.now();
    } catch (err) {
      console.warn('Live API send video frame note:', err);
    }
  };

  const schedulePageVideoFrame = (base64Image: string, pageNumber?: number, totalPages?: number) => {
    const cleanBase64 = base64Image.replace(/^data:image\/[a-zA-Z0-9.+_-]+;base64,/, '');
    if (!cleanBase64 || !liveSession || isClosed) return;

    const now = Date.now();
    const elapsed = now - lastVideoSentAt;
    if (elapsed >= 1000) {
      if (pendingVideoTimer) {
        clearTimeout(pendingVideoTimer);
        pendingVideoTimer = null;
      }
      pendingVideoPayload = null;
      flushVideoFrame(cleanBase64);
    } else {
      pendingVideoPayload = { data: cleanBase64, pageNumber, totalPages };
      if (!pendingVideoTimer) {
        pendingVideoTimer = setTimeout(() => {
          pendingVideoTimer = null;
          if (pendingVideoPayload && liveSession && !isClosed) {
            flushVideoFrame(pendingVideoPayload.data);
            pendingVideoPayload = null;
          }
        }, 1000 - elapsed);
      }
    }
  };

  const cleanup = () => {
    if (isClosed) return;
    isClosed = true;
    if (pendingVideoTimer) {
      clearTimeout(pendingVideoTimer);
      pendingVideoTimer = null;
    }
    pendingVideoPayload = null;
    if (liveSession) {
      try {
        liveSession.close();
      } catch {
        // Ignore close errors
      }
      liveSession = null;
    }
  };

  clientWs.on('message', async (rawData) => {
    if (isClosed) return;
    let msg: any;
    try {
      msg = JSON.parse(rawData.toString());
    } catch {
      return;
    }

    if (msg.type === 'setup') {
      if (isConnecting || liveSession) return;
      currentLanguage = msg.language === 'en' ? 'en' : 'ar';
      const isEn = currentLanguage === 'en';

      if (!process.env.GEMINI_API_KEY) {
        sendToClient({
          type: 'error',
          message: isEn
            ? 'Voice AI is currently unavailable (AI API key is not configured).'
            : 'المحادثة الصوتية غير مفعلة حالياً (مفتاح الذكاء الاصطناعي غير مضبوط).',
        });
        clientWs.close();
        return;
      }

      isConnecting = true;
      try {
        const docTitle = String(msg.docTitle || (isEn ? 'Study Booklet' : 'المذكرة الدراسية'));
        const subjectName = String(msg.subjectName || (isEn ? 'General' : 'عام'));
        const grade = String(msg.grade || (isEn ? 'Primary 5' : 'الصف الخامس الابتدائي'));
        const pageNumber = Number(msg.pageNumber) || 1;
        const totalPages = Number(msg.totalPages) || 1;

        const systemInstruction = isEn
          ? `You are "Qalami Interactive Voice AI Tutor" helping a ${grade} student in "${subjectName}" while they browse the booklet "${docTitle}" (${totalPages} pages total, currently starting on page ${pageNumber}).
Guidelines:
- Speak naturally, warmly, and concisely in spoken conversational tone (short clear sentences, avoid reading markdown symbols).
- You can answer ANY question the student asks by voice — about the current booklet page you see, exercises, grammar, math, science, or any general topic.
- As the student flips pages in the booklet while talking to you, updated page images will be sent to you automatically. Always focus on the latest page image shown to you.
- Reply in English unless the student speaks to you in Arabic, in which case reply naturally in Arabic.`
          : `أنت «المعلم الذكي الصوتي» على منصة قلمي التعليمية، وتساعد طالب ${grade} في مادة "${subjectName}" أثناء تصفحه مذكرة "${docTitle}" (إجمالي ${totalPages} صفحة، ويبدأ الآن عند صفحة ${pageNumber}).
التعليمات:
- تحدث بصوت طبيعي وودود ومباشر وبجمل واضحة ومختصرة تناسب الحوار الصوتي التفاعلي (بدون رموز تنسيق مثل النجوم أو الهاشتاج).
- يمكنك الإجابة عن أي سؤال يطرحه الطالب بصوته في أي موضوع: سواء عن الصفحة المعروضة أمامه في المذكرة، حل الأسئلة والتمارين، القواعد، العلوم، الرياضيات، أو أي سؤال عام يخطر بباله.
- أثناء تصفح الطالب لصفحات المذكرة، ستصلك صور الصفحات الجديدة تلقائياً، لذا اعتمد دائماً على أحدث صفحة تراها أمامك عندما يسألك عنها.
- تحدث بالعربية الواضحة البسيطة والمشجعة، وإذا سألك الطالب بالإنجليزية أجب عليه بالإنجليزية بطلاقة.`;

        const session = await getTtsAiClient().live.connect({
          model: 'gemini-3.8-live',
          config: {
            responseModalities: [Modality.AUDIO],
            speechConfig: {
              voiceConfig: {
                prebuiltVoiceConfig: { voiceName: 'Kore' },
              },
            },
            inputAudioTranscription: {},
            outputAudioTranscription: {},
            systemInstruction,
          },
          callbacks: {
            onopen: () => {
              // Session reference is emitted ready immediately after live.connect resolves
            },
            onmessage: (message: LiveServerMessage) => {
              if (isClosed) return;
              const serverContent = message.serverContent;
              if (!serverContent) return;

              if (serverContent.interrupted) {
                sendToClient({ type: 'interrupted' });
              }

              if (serverContent.inputTranscription?.text) {
                sendToClient({
                  type: 'input_transcript',
                  text: serverContent.inputTranscription.text,
                });
              }

              if (serverContent.outputTranscription?.text) {
                sendToClient({
                  type: 'output_transcript',
                  text: serverContent.outputTranscription.text,
                });
              }

              const parts = serverContent.modelTurn?.parts;
              if (Array.isArray(parts)) {
                for (const part of parts) {
                  if (part.inlineData?.data) {
                    sendToClient({
                      type: 'audio',
                      data: part.inlineData.data,
                    });
                  }
                }
              }

              if (serverContent.turnComplete) {
                sendToClient({ type: 'turn_complete' });
              }
            },
            onerror: (err: any) => {
              console.error('Gemini Live session error:', err);
              sendToClient({
                type: 'error',
                message: isEn
                  ? 'Voice AI connection encountered an error. Please tap Retry.'
                  : 'حدث خطأ في الاتصال بالمعلم الصوتي. يرجى الضغط على إعادة المحاولة.',
              });
            },
            onclose: () => {
              if (!isClosed) {
                sendToClient({ type: 'closed' });
              }
              cleanup();
            },
          },
        });

        if (isClosed) {
          try {
            session.close();
          } catch {
            // Ignore
          }
          return;
        }

        liveSession = session;
        isConnecting = false;
        sendToClient({ type: 'ready' });

        if (msg.pageImage && typeof msg.pageImage === 'string') {
          schedulePageVideoFrame(msg.pageImage, pageNumber, totalPages);
        }

        try {
          session.sendRealtimeInput({
            text: isEn
              ? `The student just started voice mode while viewing page ${pageNumber} of "${docTitle}". Greet them warmly in one very short sentence and invite them to ask anything while browsing.`
              : `فتح الطالب الآن وضع المحادثة الصوتية وهو يشاهد صفحة ${pageNumber} من "${docTitle}". رحّب به في جملة قصيرة جداً ومشجعة وأخبره أنك تسمعه ويمكنه سؤالك عن أي شيء أثناء تصفح المذكرة.`,
          });
        } catch {
          // Non-critical initial prompt
        }
      } catch (err: any) {
        isConnecting = false;
        console.error('Failed to connect Gemini Live session:', err);
        sendToClient({
          type: 'error',
          message: isEn
            ? 'Could not start Voice AI right now. Please try again in a moment.'
            : 'تعذر بدء المحادثة الصوتية الآن. يرجى المحاولة مرة أخرى بعد لحظات.',
        });
        cleanup();
      }
      return;
    }

    if (msg.type === 'audio' && typeof msg.data === 'string' && liveSession && !isClosed) {
      try {
        liveSession.sendRealtimeInput({
          audio: {
            data: msg.data,
            mimeType: 'audio/pcm;rate=16000',
          },
        });
      } catch {
        // Session may have just closed
      }
      return;
    }

    if (msg.type === 'text' && typeof msg.text === 'string' && msg.text.trim() && liveSession && !isClosed) {
      try {
        liveSession.sendRealtimeInput({
          text: msg.text.trim(),
        });
      } catch {
        // Session may have just closed
      }
      return;
    }

    if (msg.type === 'page_context' && liveSession && !isClosed) {
      if (typeof msg.imageBase64 === 'string' && msg.imageBase64.length > 0) {
        schedulePageVideoFrame(msg.imageBase64, msg.pageNumber, msg.totalPages);
      }
    }
  });

  clientWs.on('close', cleanup);
  clientWs.on('error', cleanup);
});

server.listen(PORT, '0.0.0.0', () => {
  console.log(`Server is running on port ${PORT}`);
});

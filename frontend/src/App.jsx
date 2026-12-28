import { useEffect, useRef, useState } from "react";

const API_URL = (import.meta.env.VITE_API_URL || "").replace(/\/+$/, "");
const STORAGE_KEY = "ecoassist_session_id";
const REQUEST_TIMEOUT_MS = 130_000;

const UI_TEXT = {
  en: {
    history: "History",
    close: "Close",
    loadingChats: "Loading chats...",
    noSavedChats: "No saved chats yet.",
    turnSingular: "turn",
    turnPlural: "turns",
    languageAria: "Language",
    readAloudOn: "Read aloud: On",
    readAloudOff: "Read aloud: Off",
    toggleTtsTitle: "Toggle voice output",
    ttsUnsupportedTitle: "Voice output unsupported",
    stop: "Stop",
    newChat: "New chat",
    clearHistory: "Clear history",
    downloadPdf: "Download PDF",
    confirmClearQuestion: "Clear all saved turns for this chat?",
    confirmClearBtn: "Confirm clear",
    cancel: "Cancel",
    voiceInputUnsupportedNote: "Voice input is unavailable in this browser; typing works normally.",
    voiceOutputUnsupportedNote: "Voice output is unavailable in this browser.",
    loadingHistory: "Loading conversation history...",
    switchingLanguage: "Translating chat...",
    translationFailedNote: "Translation unavailable for this message; shown in its original language.",
    emptyIntro:
      "Ask simple questions about saving water, home electricity, cutting waste, recycling, or climate action.",
    examples: [
      "How can I save water at home?",
      "How can I reduce home electricity use?",
      "How should I prepare items for recycling?",
      "What everyday habits lower my climate footprint?",
    ],
    concerns: {
      general: "General",
      water: "Water",
      electricity: "Electricity",
      waste: "Waste",
      recycling: "Recycling",
      climate: "Climate",
    },
    calmLabels: {
      not_found: "Not in knowledge base",
      off_topic: "Off-topic",
      refused: "Request declined",
    },
    recommendations: "Recommendations",
    unSdgs: "UN SDGs",
    whatItMeans: "What it means",
    whyMatchesQuestion: "Why it matches your question",
    whatYouCanDo: "What you can do",
    seeAllMappedSdgs: "See all mapped SDGs",
    sdgNote: "Relevance share based on our source mapping, not measured impact",
    sources: "Sources",
    tryAsking: "Try asking",
    thinking: "EcoAssist is thinking...",
    retry: "Retry",
    topicAria: "Sustainability topic",
    questionAria: "Sustainability question",
    placeholder: "Ask a sustainability question... (Enter to send)",
    voice: "Voice",
    listening: "Listening...",
    send: "Send",
    sending: "Sending...",
    dictateTitle: "Dictate question",
    voiceUnsupportedTitle: "Voice input unsupported",
  },
  te: {
    history: "చరిత్ర",
    close: "మూసివేయండి",
    loadingChats: "చాట్‌లు లోడ్ అవుతున్నాయి...",
    noSavedChats: "ఇంకా సేవ్ చేసిన చాట్‌లు లేవు.",
    turnSingular: "సందేశం",
    turnPlural: "సందేశాలు",
    languageAria: "భాష",
    readAloudOn: "బిగ్గరగా చదువు: ఆన్",
    readAloudOff: "బిగ్గరగా చదువు: ఆఫ్",
    toggleTtsTitle: "వాయిస్ అవుట్‌పుట్ మార్చండి",
    ttsUnsupportedTitle: "వాయిస్ అవుట్‌పుట్ సపోర్ట్ లేదు",
    stop: "ఆపండి",
    newChat: "కొత్త చాట్",
    clearHistory: "చరిత్రను తుడిచివేయండి",
    downloadPdf: "PDF డౌన్‌లోడ్",
    confirmClearQuestion: "ఈ చాట్‌లో సేవ్ చేసిన అన్ని సందేశాలను తొలగించాలా?",
    confirmClearBtn: "తొలగింపును నిర్ధారించండి",
    cancel: "రద్దు చేయండి",
    voiceInputUnsupportedNote: "ఈ బ్రౌజర్‌లో వాయిస్ ఇన్‌పుట్ అందుబాటులో లేదు; మీరు టైప్ చేయవచ్చు.",
    voiceOutputUnsupportedNote: "ఈ బ్రౌజర్‌లో వాయిస్ అవుట్‌పుట్ అందుబాటులో లేదు.",
    loadingHistory: "సంభాషణ చరిత్ర లోడ్ అవుతోంది...",
    switchingLanguage: "చాట్ భాష మారుతోంది...",
    translationFailedNote: "ఈ సందేశాన్ని అనువదించలేకపోయాము; అసలు భాషలోనే చూపిస్తున్నాము.",
    emptyIntro:
      "నీటి పొదుపు, ఇంట్లో విద్యుత్ ఆదా, చెత్త తగ్గింపు, రీసైక్లింగ్ లేదా వాతావరణ చర్యలపై సులభమైన ప్రశ్నలు అడగండి.",
    examples: [
      "ఇంట్లో నీటిని ఎలా ఆదా చేయాలి?",
      "ఇంట్లో విద్యుత్ వాడకాన్ని ఎలా తగ్గించాలి?",
      "రీసైక్లింగ్ కోసం వస్తువులను ఎలా సిద్ధం చేయాలి?",
      "రోజువారీ ఏ అలవాట్లు వాతావరణ ప్రభావాన్ని తగ్గిస్తాయి?",
    ],
    concerns: {
      general: "సాధారణం",
      water: "నీరు",
      electricity: "విద్యుత్",
      waste: "చెత్త",
      recycling: "రీసైక్లింగ్",
      climate: "వాతావరణం",
    },
    calmLabels: {
      not_found: "సమాచారం అందుబాటులో లేదు",
      off_topic: "విషయానికి సంబంధం లేదు",
      refused: "అభ్యర్థన తిరస్కరించబడింది",
    },
    recommendations: "సూచనలు",
    unSdgs: "UN SDGలు",
    whatItMeans: "దీని అర్థం ఏమిటి",
    whyMatchesQuestion: "ఇది మీ ప్రశ్నకు ఎందుకు సరిపోతుంది",
    whatYouCanDo: "మీరు ఏమి చేయవచ్చు",
    seeAllMappedSdgs: "అన్ని మ్యాప్ చేసిన SDGలను చూడండి",
    sdgNote: "ఇది మా మూలాల ఆధారంగా ఉన్న సంబంధిత వాటా మాత్రమే, కొలిచిన ప్రభావం కాదు",
    sources: "మూలాలు",
    tryAsking: "ఇలా అడగండి",
    thinking: "EcoAssist ఆలోచిస్తోంది...",
    retry: "మళ్ళీ ప్రయత్నించండి",
    topicAria: "సుస్థిరత అంశం",
    questionAria: "సుస్థిరత ప్రశ్న",
    placeholder: "పర్యావరణం గురించి ప్రశ్న అడగండి... (పంపడానికి Enter నొక్కండి)",
    voice: "వాయిస్",
    listening: "వింటోంది...",
    send: "పంపండి",
    sending: "పంపుతోంది...",
    dictateTitle: "మాట్లాడి ప్రశ్న అడగండి",
    voiceUnsupportedTitle: "వాయిస్ ఇన్‌పుట్ సపోర్ట్ లేదు",
  },
  hi: {
    history: "इतिहास",
    close: "बंद करें",
    loadingChats: "चैट लोड हो रहे हैं...",
    noSavedChats: "अभी कोई सहेजी गई चैट नहीं है।",
    turnSingular: "संदेश",
    turnPlural: "संदेश",
    languageAria: "भाषा",
    readAloudOn: "बोलकर पढ़ें: चालू",
    readAloudOff: "बोलकर पढ़ें: बंद",
    toggleTtsTitle: "वॉइस आउटपुट बदलें",
    ttsUnsupportedTitle: "वॉइस आउटपुट समर्थित नहीं है",
    stop: "रोकें",
    newChat: "नई चैट",
    clearHistory: "इतिहास साफ़ करें",
    downloadPdf: "PDF डाउनलोड",
    confirmClearQuestion: "क्या इस चैट के सभी सहेजे गए संदेश हटा दें?",
    confirmClearBtn: "हटाना पुष्टि करें",
    cancel: "रद्द करें",
    voiceInputUnsupportedNote: "इस ब्राउज़र में वॉइस इनपुट उपलब्ध नहीं है; आप टाइप कर सकते हैं।",
    voiceOutputUnsupportedNote: "इस ब्राउज़र में वॉइस आउटपुट उपलब्ध नहीं है।",
    loadingHistory: "बातचीत का इतिहास लोड हो रहा है...",
    switchingLanguage: "चैट की भाषा बदली जा रही है...",
    translationFailedNote: "इस संदेश का अनुवाद नहीं हो सका; इसे मूल भाषा में दिखाया गया है।",
    emptyIntro:
      "पानी बचाने, घर की बिजली कम करने, कचरा घटाने, रीसाइक्लिंग या जलवायु सुरक्षा से जुड़े आसान सवाल पूछें।",
    examples: [
      "घर पर पानी कैसे बचाएं?",
      "घर में बिजली का उपयोग कैसे कम करें?",
      "रीसाइक्लिंग के लिए सामान कैसे तैयार करें?",
      "रोज़ की कौन-सी आदतें जलवायु प्रभाव कम करती हैं?",
    ],
    concerns: {
      general: "सामान्य",
      water: "पानी",
      electricity: "बिजली",
      waste: "कचरा",
      recycling: "रीसाइक्लिंग",
      climate: "जलवायु",
    },
    calmLabels: {
      not_found: "जानकारी उपलब्ध नहीं",
      off_topic: "विषय से बाहर",
      refused: "अनुरोध अस्वीकृत",
    },
    recommendations: "सुझाव",
    unSdgs: "UN SDGs",
    whatItMeans: "इसका क्या अर्थ है",
    whyMatchesQuestion: "यह आपके सवाल से क्यों जुड़ा है",
    whatYouCanDo: "आप क्या कर सकते हैं",
    seeAllMappedSdgs: "सभी मैप किए गए SDG देखें",
    sdgNote: "यह हमारे स्रोत मानचित्रण पर आधारित प्रासंगिकता हिस्सा है, मापा गया प्रभाव नहीं",
    sources: "स्रोत",
    tryAsking: "यह पूछें",
    thinking: "EcoAssist सोच रहा है...",
    retry: "फिर कोशिश करें",
    topicAria: "पर्यावरण विषय",
    questionAria: "पर्यावरण प्रश्न",
    placeholder: "पर्यावरण या बचत से जुड़ा सवाल पूछें... (भेजने के लिए Enter दबाएं)",
    voice: "वॉइस",
    listening: "सुन रहा है...",
    send: "भेजें",
    sending: "भेज रहा है...",
    dictateTitle: "बोलकर सवाल लिखें",
    voiceUnsupportedTitle: "वॉइस इनपुट समर्थित नहीं है",
  },
};

const CONCERNS = [
  { id: "general" },
  { id: "water" },
  { id: "electricity" },
  { id: "waste" },
  { id: "recycling" },
  { id: "climate" },
];

const LANGUAGES = [
  { id: "en", label: "English", speechLocale: "en-IN" },
  { id: "te", label: "తెలుగు", speechLocale: "te-IN" },
  { id: "hi", label: "हिन्दी", speechLocale: "hi-IN" },
];

const SPEECH_LOCALES = {
  en: "en-IN",
  te: "te-IN",
  hi: "hi-IN",
};

const SDG_META = {
  4: { name: "Quality Education", bg: "#C5192D", color: "#FFFFFF" },
  6: { name: "Clean Water & Sanitation", bg: "#26BDE2", color: "#12302B" },
  7: { name: "Affordable & Clean Energy", bg: "#FCC30B", color: "#12302B" },
  11: { name: "Sustainable Cities & Communities", bg: "#FD9D24", color: "#12302B" },
  12: { name: "Responsible Consumption & Production", bg: "#BF8B2E", color: "#12302B" },
  13: { name: "Climate Action", bg: "#3F7E44", color: "#FFFFFF" },
};

const SDG_NAMES_BY_LANG = {
  en: {
    4: "Quality Education",
    6: "Clean Water & Sanitation",
    7: "Affordable & Clean Energy",
    11: "Sustainable Cities & Communities",
    12: "Responsible Consumption & Production",
    13: "Climate Action",
  },
  te: {
    4: "నాణ్యమైన విద్య",
    6: "స్వచ్ఛమైన నీరు మరియు పారిశుధ్యం",
    7: "అందుబాటులో ఉండే మరియు స్వచ్ఛమైన శక్తి",
    11: "స్థిరమైన నగరాలు మరియు సమాజాలు",
    12: "బాధ్యతాయుతమైన వినియోగం మరియు ఉత్పత్తి",
    13: "వాతావరణ చర్య",
  },
  hi: {
    4: "गुणवत्तापूर्ण शिक्षा",
    6: "स्वच्छ जल और स्वच्छता",
    7: "सस्ती और स्वच्छ ऊर्जा",
    11: "टिकाऊ शहर और समुदाय",
    12: "जिम्मेदार उपभोग और उत्पादन",
    13: "जलवायु कार्रवाई",
  },
};

function findMatchingVoice(voices, langCode) {
  if (!Array.isArray(voices) || voices.length === 0) return null;
  const target = (langCode || "en").toLowerCase();
  const preferredLocale = `${target}-in`;
  return (
    voices.find((v) => v.lang && v.lang.toLowerCase() === preferredLocale) ||
    voices.find((v) => v.lang && v.lang.toLowerCase().startsWith(`${target}-`)) ||
    voices.find((v) => v.lang && v.lang.toLowerCase() === target) ||
    null
  );
}

function safeHttpUrl(url) {
  if (!url || typeof url !== "string") return null;
  try {
    const parsed = new URL(url);
    return parsed.protocol === "http:" || parsed.protocol === "https:" ? parsed.href : null;
  } catch {
    return null;
  }
}

function getSpeechRecognitionCtor() {
  if (typeof window === "undefined") return null;
  return window.SpeechRecognition || window.webkitSpeechRecognition || null;
}

function hasSpeechSynthesis() {
  return (
    typeof window !== "undefined" &&
    "speechSynthesis" in window &&
    typeof SpeechSynthesisUtterance !== "undefined"
  );
}

export default function App() {
  const [messages, setMessages] = useState([]);
  const [sessions, setSessions] = useState([]);
  const [sessionsLoading, setSessionsLoading] = useState(false);
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [sessionId, setSessionId] = useState(() => {
    try {
      return localStorage.getItem(STORAGE_KEY) || null;
    } catch {
      return null;
    }
  });
  const [concern, setConcern] = useState("general");
  const [language, setLanguage] = useState("en");
  const [question, setQuestion] = useState("");
  const [loading, setLoading] = useState(false);
  const [historyLoading, setHistoryLoading] = useState(false);
  const [error, setError] = useState("");
  const [failedRequest, setFailedRequest] = useState(null);
  const [confirmClear, setConfirmClear] = useState(false);

  const [listening, setListening] = useState(false);
  const [voiceInputNote, setVoiceInputNote] = useState("");
  const [ttsEnabled, setTtsEnabled] = useState(false);
  const [speaking, setSpeaking] = useState(false);
  const [ttsNote, setTtsNote] = useState("");
  const [voices, setVoices] = useState([]);

  const inFlightRef = useRef(false);
  const recognitionRef = useRef(null);
  const threadEndRef = useRef(null);
  const historyRequestIdRef = useRef(0);
  const skipHistoryLoadSessionRef = useRef(null);

  const ui = UI_TEXT[language] || UI_TEXT.en;
  const speechInputSupported = Boolean(getSpeechRecognitionCtor());
  const speechOutputSupported = hasSpeechSynthesis();

  useEffect(() => {
    threadEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, loading]);

  useEffect(() => {
    return () => {
      recognitionRef.current?.stop();
      if (hasSpeechSynthesis()) {
        window.speechSynthesis.cancel();
      }
    };
  }, []);

  useEffect(() => {
    refreshSessions();
  }, []);

  useEffect(() => {
    if (!hasSpeechSynthesis()) return undefined;
    const syncVoices = () => setVoices(window.speechSynthesis.getVoices());
    syncVoices();
    window.speechSynthesis.addEventListener("voiceschanged", syncVoices);
    return () => {
      window.speechSynthesis.removeEventListener("voiceschanged", syncVoices);
    };
  }, []);

  useEffect(() => {
    if (!sessionId || !API_URL) {
      historyRequestIdRef.current += 1;
      setHistoryLoading(false);
      return;
    }

    if (skipHistoryLoadSessionRef.current && skipHistoryLoadSessionRef.current === sessionId) {
      skipHistoryLoadSessionRef.current = null;
      return;
    }

    let cancelled = false;
    const controller = new AbortController();
    const requestId = ++historyRequestIdRef.current;

    setHistoryLoading(true);
    setError("");

    fetch(
      `${API_URL}/history/${encodeURIComponent(sessionId)}?language=${encodeURIComponent(language)}`,
      { signal: controller.signal }
    )
      .then(async (res) => {
        const data = await res.json().catch(() => null);
        if (!res.ok) {
          throw new Error(data?.error || `Could not load history (${res.status})`);
        }
        return Array.isArray(data) ? data : [];
      })
      .then((turns) => {
        if (cancelled || requestId !== historyRequestIdRef.current) return;
        const loaded = [];
        for (const turn of turns) {
          loaded.push({
            id: `${turn.turn_id}-user`,
            role: "user",
            text: turn.question,
            concern: turn.concern,
          });
          loaded.push({
            id: `${turn.turn_id}-assistant`,
            role: "assistant",
            data: turn.response,
            translationFailed: Boolean(turn.translation_failed),
          });
        }
        setMessages(loaded);
      })
      .catch((err) => {
        if (cancelled || requestId !== historyRequestIdRef.current || err?.name === "AbortError") {
          return;
        }
        setError(
          err instanceof TypeError
            ? "Cannot reach the backend to load chat history."
            : err.message || "Could not load chat history."
        );
      })
      .finally(() => {
        if (!cancelled && requestId === historyRequestIdRef.current) {
          setHistoryLoading(false);
        }
      });

    return () => {
      cancelled = true;
      controller.abort();
    };
  }, [sessionId, language]);

  async function refreshSessions() {
    if (!API_URL) return;
    setSessionsLoading(true);
    try {
      const res = await fetch(`${API_URL}/sessions`);
      const data = await res.json().catch(() => null);
      if (res.ok && Array.isArray(data)) {
        setSessions(data);
      }
    } catch {
      // Keep existing list if backend is temporarily unreachable
    } finally {
      setSessionsLoading(false);
    }
  }

  function formatSessionTime(iso) {
    if (!iso) return "";
    const date = new Date(iso);
    if (Number.isNaN(date.getTime())) return "";
    return date.toLocaleString(undefined, {
      month: "short",
      day: "numeric",
      hour: "2-digit",
      minute: "2-digit",
    });
  }

  function handleSelectSession(targetId) {
    if (loading || !targetId) return;
    stopSpeaking();
    skipHistoryLoadSessionRef.current = null;
    setConfirmClear(false);
    setFailedRequest(null);
    setError("");
    setDrawerOpen(false);
    if (targetId === sessionId) return;
    setSessionId(targetId);
    try {
      localStorage.setItem(STORAGE_KEY, targetId);
    } catch {
      // Ignore storage restrictions
    }
  }

  function handleLanguageChange(nextLanguage) {
    if (loading || listening) return;
    stopSpeaking();
    skipHistoryLoadSessionRef.current = null;
    setTtsNote("");
    setError("");
    setLanguage(nextLanguage);
  }

  function stopSpeaking() {
    if (hasSpeechSynthesis()) {
      window.speechSynthesis.cancel();
    }
    setSpeaking(false);
  }

  function speakReply(data) {
    if (!ttsEnabled || !hasSpeechSynthesis() || !data?.answer) return;

    const replyLang = data.language || language;
    const availableVoices = voices.length > 0 ? voices : window.speechSynthesis.getVoices();
    const matchedVoice = findMatchingVoice(availableVoices, replyLang);

    if (!matchedVoice) {
      setSpeaking(false);
      const langLabel = LANGUAGES.find((l) => l.id === replyLang)?.label || replyLang;
      setTtsNote(`No ${langLabel} voice is available in this browser; reply kept as text.`);
      return;
    }

    setTtsNote("");
    try {
      window.speechSynthesis.cancel();
      const parts = [data.answer];
      if (Array.isArray(data.recommendations) && data.recommendations.length > 0) {
        parts.push(data.recommendations.join(". "));
      }
      const utterance = new SpeechSynthesisUtterance(parts.join(" "));
      utterance.voice = matchedVoice;
      utterance.lang = matchedVoice.lang || SPEECH_LOCALES[replyLang] || "en-IN";
      utterance.onstart = () => setSpeaking(true);
      utterance.onend = () => setSpeaking(false);
      utterance.onerror = (event) => {
        setSpeaking(false);
        if (event.error !== "interrupted" && event.error !== "canceled") {
          setTtsNote("Voice output was blocked or unavailable. You can still read all replies.");
        }
      };
      window.speechSynthesis.speak(utterance);
    } catch {
      setSpeaking(false);
      setTtsNote("Voice output is unavailable in this browser.");
    }
  }

  async function sendChat(textToSend, concernToSend) {
    const trimmed = textToSend.trim();
    if (!trimmed || inFlightRef.current || historyLoading) return;

    if (!API_URL) {
      setError("Missing VITE_API_URL in frontend/.env");
      return;
    }

    inFlightRef.current = true;
    setLoading(true);
    setError("");
    setFailedRequest(null);
    setConfirmClear(false);

    const pendingId = `pending-${Date.now()}`;
    setMessages((prev) => [
      ...prev,
      {
        id: pendingId,
        role: "user",
        text: trimmed,
        concern: concernToSend,
      },
    ]);

    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);

    try {
      const payload = { question: trimmed, concern: concernToSend, language };
      if (sessionId) {
        payload.session_id = sessionId;
      }

      let response;
      try {
        response = await fetch(`${API_URL}/chat`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
          signal: controller.signal,
        });
      } catch (fetchErr) {
        if (fetchErr?.name === "AbortError") {
          throw new Error("Request timed out after 130 seconds. Please try again.");
        }
        throw new Error("Cannot reach the backend. Is it running?");
      }

      const data = await response.json().catch(() => null);
      if (!response.ok) {
        throw new Error(data?.error || `Request failed with status ${response.status}`);
      }

      if (data.session_id && data.session_id !== sessionId) {
        skipHistoryLoadSessionRef.current = data.session_id;
        setSessionId(data.session_id);
        try {
          localStorage.setItem(STORAGE_KEY, data.session_id);
        } catch {
          // Ignore storage restrictions
        }
      }

      setQuestion("");
      setMessages((prev) => [
        ...prev.map((m) =>
          m.id === pendingId && data.turn_id ? { ...m, id: `${data.turn_id}-user` } : m
        ),
        {
          id: `${data.turn_id || Date.now()}-assistant`,
          role: "assistant",
          data,
        },
      ]);
      speakReply(data);
      refreshSessions();
    } catch (err) {
      setMessages((prev) => prev.filter((m) => m.id !== pendingId));
      setQuestion(trimmed);
      setFailedRequest({ question: trimmed, concern: concernToSend });
      setError(err instanceof Error ? err.message : "Something went wrong");
    } finally {
      clearTimeout(timeoutId);
      inFlightRef.current = false;
      setLoading(false);
    }
  }

  function handleSubmit(event) {
    event.preventDefault();
    if (!question.trim() || loading || historyLoading || inFlightRef.current) return;
    sendChat(question, concern);
  }

  function handleKeyDown(event) {
    if (event.key === "Enter" && !event.shiftKey && !eIsComposing(event)) {
      event.preventDefault();
      if (question.trim() && !loading && !historyLoading && !inFlightRef.current) {
        sendChat(question, concern);
      }
    }
  }

  function eIsComposing(event) {
    return Boolean(event.nativeEvent?.isComposing);
  }

  function handleRetry() {
    if (!failedRequest || loading || inFlightRef.current) return;
    sendChat(failedRequest.question, failedRequest.concern);
  }

  function handleNewChat() {
    if (loading) return;
    stopSpeaking();
    recognitionRef.current?.stop();
    setListening(false);
    setConfirmClear(false);
    setFailedRequest(null);
    setError("");
    setMessages([]);
    setSessionId(null);
    try {
      localStorage.removeItem(STORAGE_KEY);
    } catch {
      // Ignore storage restrictions
    }
  }

  async function handleConfirmClear() {
    if (!sessionId || loading || !API_URL) return;

    stopSpeaking();
    setLoading(true);
    setError("");
    try {
      const response = await fetch(`${API_URL}/history/${encodeURIComponent(sessionId)}`, {
        method: "DELETE",
      });
      const data = await response.json().catch(() => null);
      if (!response.ok) {
        throw new Error(data?.error || `Failed to clear history (${response.status})`);
      }
      setMessages([]);
      setFailedRequest(null);
      setConfirmClear(false);
      refreshSessions();
    } catch (err) {
      setError(
        err instanceof TypeError
          ? "Cannot reach the backend to clear history."
          : err.message || "Could not clear history."
      );
    } finally {
      setLoading(false);
    }
  }

  function handleToggleVoiceInput() {
    const Recognition = getSpeechRecognitionCtor();
    if (!Recognition) {
      setVoiceInputNote("Voice input is not supported in this browser. You can type your question.");
      return;
    }

    if (listening && recognitionRef.current) {
      recognitionRef.current.stop();
      return;
    }

    setVoiceInputNote("");
    try {
      const recognition = new Recognition();
      recognition.lang = SPEECH_LOCALES[language] || "en-IN";
      recognition.interimResults = false;
      recognition.maxAlternatives = 1;

      recognition.onstart = () => setListening(true);
      recognition.onresult = (event) => {
        const transcript = event.results?.[0]?.[0]?.transcript?.trim();
        if (transcript) {
          setQuestion((prev) => {
            const combined = prev.trim() ? `${prev.trim()} ${transcript}` : transcript;
            return combined.slice(0, 500);
          });
        }
      };
      recognition.onerror = (event) => {
        setListening(false);
        if (event.error === "not-allowed" || event.error === "service-not-allowed") {
          setVoiceInputNote("Microphone access was denied. You can still type your question.");
        } else if (event.error !== "aborted") {
          setVoiceInputNote("Could not capture voice input. Please try again or type instead.");
        }
      };
      recognition.onend = () => {
        setListening(false);
        recognitionRef.current = null;
      };

      recognitionRef.current = recognition;
      recognition.start();
    } catch {
      setListening(false);
      setVoiceInputNote("Voice input could not start. Typing still works.");
    }
  }

  function handleToggleTts() {
    if (!speechOutputSupported) {
      setTtsNote("Voice output is not supported in this browser.");
      return;
    }
    setTtsNote("");
    if (ttsEnabled) {
      stopSpeaking();
      setTtsEnabled(false);
    } else {
      setTtsEnabled(true);
    }
  }

  return (
    <div className="layout">
      {drawerOpen && (
        <div
          className="drawer-backdrop"
          onClick={() => setDrawerOpen(false)}
          aria-hidden="true"
        />
      )}

      <aside className={`sidebar ${drawerOpen ? "is-open" : ""}`} aria-label={ui.history}>
        <div className="sidebar-header">
          <h2>{ui.history}</h2>
          <button
            type="button"
            className="btn-secondary drawer-close"
            onClick={() => setDrawerOpen(false)}
          >
            {ui.close}
          </button>
        </div>

        <div className="session-list">
          {sessionsLoading && sessions.length === 0 && (
            <p className="sidebar-empty">{ui.loadingChats}</p>
          )}

          {!sessionsLoading && sessions.length === 0 && (
            <p className="sidebar-empty">{ui.noSavedChats}</p>
          )}

          {sessions.map((item) => (
            <button
              key={item.session_id}
              type="button"
              className={`session-item ${item.session_id === sessionId ? "is-active" : ""}`}
              onClick={() => handleSelectSession(item.session_id)}
              disabled={loading}
            >
              <span className="session-title">{item.title}</span>
              <span className="session-meta">
                {item.turn_count} {item.turn_count === 1 ? ui.turnSingular : ui.turnPlural}
                {item.last_updated ? ` · ${formatSessionTime(item.last_updated)}` : ""}
              </span>
            </button>
          ))}
        </div>
      </aside>

      <div className="main-pane">
        <div className="app-shell">
          <header className="header">
            <div className="brand">
              <button
                type="button"
                className="btn-secondary drawer-toggle"
                onClick={() => setDrawerOpen((prev) => !prev)}
                aria-expanded={drawerOpen}
              >
                {ui.history}
              </button>
              <span className="brand-dot" aria-hidden="true" />
              <h1>EcoAssist AI</h1>
            </div>

        <div className="header-actions">
          <select
            className="lang-select"
            aria-label={ui.languageAria}
            value={language}
            onChange={(e) => handleLanguageChange(e.target.value)}
            disabled={loading || listening}
          >
            {LANGUAGES.map((lang) => (
              <option key={lang.id} value={lang.id}>
                {lang.label}
              </option>
            ))}
          </select>

          <button
            type="button"
            className={`btn-secondary ${ttsEnabled ? "is-active" : ""}`}
            onClick={handleToggleTts}
            aria-pressed={ttsEnabled}
            disabled={!speechOutputSupported}
            title={speechOutputSupported ? ui.toggleTtsTitle : ui.ttsUnsupportedTitle}
          >
            {ttsEnabled ? ui.readAloudOn : ui.readAloudOff}
          </button>

          {speaking && (
            <button type="button" className="btn-accent" onClick={stopSpeaking}>
              {ui.stop}
            </button>
          )}

          <button
            type="button"
            className="btn-secondary"
            onClick={handleNewChat}
            disabled={loading}
          >
            {ui.newChat}
          </button>

          <button
            type="button"
            className="btn-secondary"
            onClick={() => setConfirmClear((prev) => !prev)}
            disabled={!sessionId || loading || messages.length === 0}
          >
            {ui.clearHistory}
          </button>

          <button
            type="button"
            className="btn-secondary"
            onClick={() => window.print()}
            disabled={messages.length === 0}
          >
            {ui.downloadPdf}
          </button>
        </div>
      </header>

      {confirmClear && (
        <div className="confirm-bar" role="region" aria-label={ui.clearHistory}>
          <span>{ui.confirmClearQuestion}</span>
          <div className="confirm-actions">
            <button type="button" className="btn-danger" onClick={handleConfirmClear} disabled={loading}>
              {ui.confirmClearBtn}
            </button>
            <button type="button" className="btn-secondary" onClick={() => setConfirmClear(false)}>
              {ui.cancel}
            </button>
          </div>
        </div>
      )}

      {(!speechInputSupported || !speechOutputSupported || voiceInputNote || ttsNote) && (
        <div className="voice-notes" aria-live="polite">
          {!speechInputSupported && <span>{ui.voiceInputUnsupportedNote} </span>}
          {!speechOutputSupported && <span>{ui.voiceOutputUnsupportedNote} </span>}
          {voiceInputNote && <span>{voiceInputNote} </span>}
          {ttsNote && <span>{ttsNote}</span>}
        </div>
      )}

      <main className="thread" aria-live="polite">
        {historyLoading && messages.length === 0 && (
          <div className="status-banner" role="status">
            {ui.loadingHistory}
          </div>
        )}

        {!historyLoading && messages.length === 0 && (
          <section className="empty-state">
            <p className="empty-intro">{ui.emptyIntro}</p>
            <div className="example-grid">
              {ui.examples.map((example) => (
                <button
                  key={example}
                  type="button"
                  className="example-btn"
                  onClick={() => sendChat(example, concern)}
                  disabled={loading || historyLoading}
                >
                  {example}
                </button>
              ))}
            </div>
          </section>
        )}

        {messages.map((msg) => {
          if (msg.role === "user") {
            return (
              <div key={msg.id} className="msg-row msg-row-user">
                <div className="bubble bubble-user">
                  <p className="msg-text">{msg.text}</p>
                </div>
              </div>
            );
          }

          const { data } = msg;
          const isCalmNotice =
            data.type === "not_found" || data.type === "off_topic" || data.type === "refused";
          const noticeLabel = ui.calmLabels[data.type];

          return (
            <div key={msg.id} className="msg-row msg-row-assistant">
              <article className={`bubble bubble-assistant ${isCalmNotice ? "bubble-calm" : ""}`}>
                {noticeLabel && <div className="calm-label">{noticeLabel}</div>}

                {msg.translationFailed && (
                  <div className="translation-note">{ui.translationFailedNote}</div>
                )}

                <p className="msg-text">{data.answer}</p>

                {Array.isArray(data.recommendations) && data.recommendations.length > 0 && (
                  <div className="reply-section">
                    <h2>{ui.recommendations}</h2>
                    <ul className="rec-list">
                      {data.recommendations.map((rec, index) => (
                        <li key={index}>{rec}</li>
                      ))}
                    </ul>
                  </div>
                )}

                {(data.primary_sdg || (Array.isArray(data.sdgs) && data.sdgs.length > 0)) && (
                  <div className="reply-section">
                    <h2>{ui.unSdgs}</h2>

                    {data.primary_sdg && (() => {
                      const primary = data.primary_sdg;
                      const primaryMeta = SDG_META[primary.sdg] || {
                        name: `SDG ${primary.sdg}`,
                        bg: "#0F6B5C",
                        color: "#FFFFFF",
                      };
                      const replyLang = data.language || "en";
                      const primaryName =
                        primary.name || SDG_NAMES_BY_LANG[replyLang]?.[primary.sdg] || primaryMeta.name;
                      return (
                        <div
                          className="primary-sdg-card"
                          style={{ borderColor: primaryMeta.bg }}
                        >
                          <div
                            className="primary-sdg-header"
                            style={{ backgroundColor: primaryMeta.bg, color: primaryMeta.color }}
                          >
                            <span className="primary-sdg-title">
                              SDG {primary.sdg} · {primaryName}
                            </span>
                            <span className="primary-sdg-pct">{primary.percent}%</span>
                          </div>
                          <div className="primary-sdg-body">
                            <div className="primary-sdg-row">
                              <span className="primary-sdg-label">{ui.whatItMeans}</span>
                              <p>{primary.meaning}</p>
                            </div>
                            <div className="primary-sdg-row">
                              <span className="primary-sdg-label">{ui.whyMatchesQuestion}</span>
                              <p>{primary.why_this_question}</p>
                            </div>
                            <div className="primary-sdg-row">
                              <span className="primary-sdg-label">{ui.whatYouCanDo}</span>
                              <p>{primary.what_you_can_do}</p>
                            </div>
                          </div>
                        </div>
                      );
                    })()}

                    {!data.primary_sdg && Array.isArray(data.sdgs) && data.sdgs.length > 0 && (
                      <div className="sdg-list">
                        {data.sdgs.map((sdgNum) => {
                          const meta = SDG_META[sdgNum] || {
                            name: `SDG ${sdgNum}`,
                            bg: "#0F6B5C",
                            color: "#FFFFFF",
                          };
                          const replyLang = data.language || "en";
                          const localName =
                            SDG_NAMES_BY_LANG[replyLang]?.[sdgNum] || meta.name;
                          return (
                            <span
                              key={sdgNum}
                              className="sdg-badge"
                              style={{ backgroundColor: meta.bg, color: meta.color }}
                            >
                              SDG {sdgNum} · {localName}
                            </span>
                          );
                        })}
                      </div>
                    )}

                    {Array.isArray(data.sdg_breakdown) && data.sdg_breakdown.length > 0 && (
                      <>
                        <details className="sdg-all-details">
                          <summary className="sdg-all-toggle">{ui.seeAllMappedSdgs}</summary>
                          <div className="sdg-breakdown">
                            {Array.isArray(data.sdgs) && data.sdgs.length > 0 && (
                              <div className="sdg-list">
                                {data.sdgs.map((sdgNum) => {
                                  const meta = SDG_META[sdgNum] || {
                                    name: `SDG ${sdgNum}`,
                                    bg: "#0F6B5C",
                                    color: "#FFFFFF",
                                  };
                                  const replyLang = data.language || "en";
                                  const localName =
                                    SDG_NAMES_BY_LANG[replyLang]?.[sdgNum] || meta.name;
                                  return (
                                    <span
                                      key={sdgNum}
                                      className="sdg-badge"
                                      style={{ backgroundColor: meta.bg, color: meta.color }}
                                    >
                                      SDG {sdgNum} · {localName}
                                    </span>
                                  );
                                })}
                              </div>
                            )}

                            {data.sdg_breakdown.map((item) => {
                              const meta = SDG_META[item.sdg] || {
                                name: `SDG ${item.sdg}`,
                                bg: "#0F6B5C",
                                color: "#FFFFFF",
                              };
                              const replyLang = data.language || "en";
                              const localName =
                                item.name || SDG_NAMES_BY_LANG[replyLang]?.[item.sdg] || meta.name;
                              const widthPct = Math.min(Math.max(Number(item.percent) || 0, 0), 100);
                              return (
                                <div key={item.sdg} className="sdg-bar-item">
                                  <div className="sdg-bar-top">
                                    <span className="sdg-bar-name">
                                      SDG {item.sdg} · {localName}
                                    </span>
                                    <span className="sdg-bar-pct">{item.percent}%</span>
                                  </div>
                                  <div className="sdg-bar-track" aria-hidden="true">
                                    <div
                                      className="sdg-bar-fill"
                                      style={{ width: `${widthPct}%`, backgroundColor: meta.bg }}
                                    />
                                  </div>
                                  <p className="sdg-bar-reason">{item.reason}</p>
                                </div>
                              );
                            })}
                            <p className="sdg-note">{ui.sdgNote}</p>
                          </div>
                        </details>

                        <div className="sdg-breakdown sdg-print-only">
                          {data.sdg_breakdown.map((item) => {
                            const meta = SDG_META[item.sdg] || {
                              name: `SDG ${item.sdg}`,
                              bg: "#0F6B5C",
                              color: "#FFFFFF",
                            };
                            const replyLang = data.language || "en";
                            const localName =
                              item.name || SDG_NAMES_BY_LANG[replyLang]?.[item.sdg] || meta.name;
                            const widthPct = Math.min(Math.max(Number(item.percent) || 0, 0), 100);
                            return (
                              <div key={item.sdg} className="sdg-bar-item">
                                <div className="sdg-bar-top">
                                  <span className="sdg-bar-name">
                                    SDG {item.sdg} · {localName}
                                  </span>
                                  <span className="sdg-bar-pct">{item.percent}%</span>
                                </div>
                                <div className="sdg-bar-track" aria-hidden="true">
                                  <div
                                    className="sdg-bar-fill"
                                    style={{ width: `${widthPct}%`, backgroundColor: meta.bg }}
                                  />
                                </div>
                                <p className="sdg-bar-reason">{item.reason}</p>
                              </div>
                            );
                          })}
                          <p className="sdg-note">{ui.sdgNote}</p>
                        </div>
                      </>
                    )}
                  </div>
                )}

                {Array.isArray(data.sources) && data.sources.length > 0 && (
                  <div className="reply-section">
                    <h2>{ui.sources}</h2>
                    <ul className="source-list">
                      {data.sources.map((src) => {
                        const href = safeHttpUrl(src.url);
                        return (
                          <li key={src.id}>
                            {href ? (
                              <>
                                <a href={href} target="_blank" rel="noopener noreferrer">
                                  {src.title}
                                </a>
                                <span className="print-source-url"> ({href})</span>
                              </>
                            ) : (
                              <span>{src.title}</span>
                            )}
                          </li>
                        );
                      })}
                    </ul>
                  </div>
                )}

                {Array.isArray(data.suggested_questions) && data.suggested_questions.length > 0 && (
                  <div className="reply-section suggestions-section">
                    <h2>{ui.tryAsking}</h2>
                    <div className="suggestions">
                      {data.suggested_questions.map((sq, index) => (
                        <button
                          key={index}
                          type="button"
                          className="suggestion-chip"
                          onClick={() => sendChat(sq, concern)}
                          disabled={loading || historyLoading}
                        >
                          {sq}
                        </button>
                      ))}
                    </div>
                  </div>
                )}
              </article>
            </div>
          );
        })}

        {loading && (
          <div className="msg-row msg-row-assistant">
            <div className="bubble bubble-assistant loading-bubble" role="status">
              <span className="dot" />
              <span className="dot" />
              <span className="dot" />
              <span className="loading-text">{ui.thinking}</span>
            </div>
          </div>
        )}

        <div ref={threadEndRef} />
      </main>

      <footer className="composer-dock">
        {historyLoading && messages.length > 0 && (
          <div className="history-loading-inline" role="status" aria-live="polite">
            <span className="dot" />
            <span>{ui.switchingLanguage}</span>
          </div>
        )}

        {error && (
          <div className="error-banner" role="alert">
            <span>{error}</span>
            {failedRequest && (
              <button
                type="button"
                className="btn-retry"
                onClick={handleRetry}
                disabled={loading || historyLoading}
              >
                {ui.retry}
              </button>
            )}
          </div>
        )}

        <div className="concern-row" role="group" aria-label={ui.topicAria}>
          {CONCERNS.map((item) => (
            <button
              key={item.id}
              type="button"
              className={`concern-chip ${concern === item.id ? "is-selected" : ""}`}
              onClick={() => setConcern(item.id)}
              aria-pressed={concern === item.id}
              disabled={loading}
            >
              {ui.concerns[item.id] || item.id}
            </button>
          ))}
        </div>

        <form className="composer-form" onSubmit={handleSubmit}>
          <textarea
            rows={2}
            maxLength={500}
            placeholder={ui.placeholder}
            aria-label={ui.questionAria}
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            onKeyDown={handleKeyDown}
            disabled={loading}
          />

          <div className="composer-buttons">
            <button
              type="button"
              className={`btn-mic ${listening ? "is-listening" : ""}`}
              onClick={handleToggleVoiceInput}
              disabled={loading || !speechInputSupported}
              aria-pressed={listening}
              title={
                speechInputSupported
                  ? `${ui.dictateTitle} (${SPEECH_LOCALES[language] || "en-IN"})`
                  : ui.voiceUnsupportedTitle
              }
            >
              {listening ? ui.listening : ui.voice}
            </button>

            <button
              type="submit"
              className="btn-send"
              disabled={!question.trim() || loading || historyLoading}
            >
              {loading ? ui.sending : ui.send}
            </button>
          </div>
        </form>
      </footer>
        </div>
      </div>
    </div>
  );
}

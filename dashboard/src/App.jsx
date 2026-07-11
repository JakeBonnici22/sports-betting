import { useState, useEffect, useCallback, useRef } from 'react'
import { createPortal } from 'react-dom'
import {
  LineChart, Line, AreaChart, Area, BarChart, Bar, XAxis, YAxis,
  CartesianGrid, Tooltip, ResponsiveContainer, ReferenceLine, Legend
} from 'recharts'
import {
  TrendingUp, TrendingDown, Activity, Target,
  RefreshCw, AlertCircle, CheckCircle, Clock,
  BarChart2, Zap, Trophy, Radio, Trash2, ExternalLink,
  FlaskConical, GitBranch
} from 'lucide-react'

const API = '/api'
const POLL_FAST      = 20_000
const POLL_SLOW      = 60_000
const POLL_VERY_SLOW = 300_000

const COLORS = {
  green:  '#10b981',
  red:    '#ef4444',
  blue:   '#3b82f6',
  yellow: '#f59e0b',
  purple: '#8b5cf6',
  gray:   '#6b7280',
  teal:   '#14b8a6',
  orange: '#f97316',
}

const SPORT_COLORS = {
  soccer:      '#3b82f6',
  tennis:      '#10b981',
  cs2:         '#f59e0b',
  cricket:     '#f97316',
  golf:        '#14b8a6',
  soccer_btts: '#8b5cf6',
  mma:         '#ec4899',
  darts:       '#06b6d4',
}

// ── Hooks ──────────────────────────────────────────────────────────────────────

function usePolling(path, interval, deps = []) {
  const [data, setData]               = useState(null)
  const [loading, setLoading]         = useState(true)
  const [error, setError]             = useState(null)
  const [lastUpdated, setLastUpdated] = useState(null)
  const timerRef = useRef(null)

  // eslint-disable-next-line react-hooks/exhaustive-deps
  const fetchData = useCallback(async () => {
    try {
      const res = await fetch(`${API}${path}`)
      if (!res.ok) throw new Error(`HTTP ${res.status}`)
      setData(await res.json())
      setError(null)
      setLastUpdated(new Date())
    } catch (e) {
      setError(e.message)
    } finally {
      setLoading(false)
    }
  }, [path, ...deps]) // eslint-disable-line

  useEffect(() => {
    fetchData()
    timerRef.current = setInterval(fetchData, interval)
    return () => clearInterval(timerRef.current)
  }, [fetchData, interval])

  return { data, loading, error, lastUpdated, refetch: fetchData }
}

async function triggerAction(path) {
  const res = await fetch(`${API}${path}`, { method: 'POST' })
  return res.json()
}

// ── Helpers ────────────────────────────────────────────────────────────────────

function fmt(n, digits = 2) {
  const v = parseFloat(n || 0)
  return isNaN(v) ? '—' : v.toFixed(digits)
}

function pnlClass(v) {
  return parseFloat(v) >= 0 ? 'text-green-400' : 'text-red-400'
}

function pnlStr(v, unit = 'u') {
  const n = parseFloat(v || 0)
  if (isNaN(n)) return '—'
  return `${n >= 0 ? '+' : ''}${n.toFixed(2)}${unit}`
}

function safePct(numerator, denominator) {
  const n = parseFloat(numerator || 0)
  const d = parseFloat(denominator || 0)
  if (!d || isNaN(d) || isNaN(n)) return 0
  return (n / d) * 100
}

// ── Primitives ─────────────────────────────────────────────────────────────────

function LiveDot({ lastUpdated }) {
  const [pulse, setPulse] = useState(false)
  const prev = useRef(null)
  useEffect(() => {
    if (lastUpdated && lastUpdated !== prev.current) {
      prev.current = lastUpdated
      setPulse(true)
      const t = setTimeout(() => setPulse(false), 1200)
      return () => clearTimeout(t)
    }
  }, [lastUpdated])
  return (
    <span className="inline-flex items-center gap-1.5">
      <span className={`w-2 h-2 rounded-full transition-all duration-300 ${pulse ? 'bg-green-300 scale-125' : 'bg-green-500'}`} />
      <span className="text-gray-500 text-xs">
        {lastUpdated ? lastUpdated.toLocaleTimeString() : 'connecting…'}
      </span>
    </span>
  )
}

// ── Glossary + tooltips ──────────────────────────────────────────────────────

const GLOSSARY = {
  clv: "Closing Line Value — how much better your bet price was than the final pre-match market price. Consistently positive CLV is the strongest evidence of a real edge (it shows in ~50 bets vs thousands for raw P&L).",
  edge: "Value Edge — your model probability minus the market vig-removed implied probability. The expected-value advantage on the bet.",
  roi: "Return on Investment — net profit as a percentage of total amount staked.",
  pnl: "Profit & Loss in units (u). 1u = 1% of starting bankroll.",
  modelvs: "Model probability vs the market implied probability (vig-removed). The gap is your edge.",
  kelly: "Fractional-Kelly stake as a % of bankroll. Quarter-Kelly is used — it sizes bets by edge while limiting drawdown risk.",
  odds: "Decimal odds — total return per unit staked (incl. your stake). 2.00 = even money.",
  auc: "Area Under the ROC Curve — model discrimination. 0.5 = random, 1.0 = perfect. ~0.75+ is strong for sports.",
  calibration: "Calibration error (ECE) — how well predicted probabilities match real frequencies. Lower is better; under ~0.05 is well-calibrated.",
  logloss: "Log Loss — penalizes confident wrong predictions. Lower is better.",
  accuracy: "Share of predictions where the favoured side was correct.",
  brier: "Brier score — mean squared error of probabilities. 0 = perfect, 0.25 = coin-flip. Lower is better.",
  confidence: "Bet conviction from edge size + Kelly stake. HIGH >=12% edge, MEDIUM >=7%, LOW >=3%.",
  status: "Bet outcome: WON / LOST / OPEN (awaiting result).",
  market_status: "approved/LIVE = validated for real money; paper_only/TRACKING = tracked on paper until its edge is proven via CLV.",
  win_rate: "Win rate — settled bets won as a % of all settled bets (won + lost).",
  exposure: "Open exposure — total staked on unsettled bets, as a % of current bankroll.",
}

function InfoTip({ text }) {
  const [show, setShow] = useState(false)
  const [pos, setPos]   = useState({ x: 0, y: 0, below: false })
  const ref = useRef(null)
  const open = () => {
    const r = ref.current && ref.current.getBoundingClientRect()
    if (r) {
      const below = r.top < 90
      setPos({ x: r.left + r.width / 2, y: below ? r.bottom + 8 : r.top - 8, below })
    }
    setShow(true)
  }
  if (!text) return null
  return (
    <span ref={ref} className="relative inline-flex align-middle">
      <span
        onMouseEnter={open}
        onMouseLeave={() => setShow(false)}
        onClick={(e) => { e.stopPropagation(); show ? setShow(false) : open() }}
        className="ml-1 w-4 h-4 inline-flex items-center justify-center rounded-full border border-gray-500 text-gray-300 text-[10px] font-bold leading-none cursor-help hover:bg-blue-500 hover:border-blue-400 hover:text-white transition-colors select-none"
        aria-label={text}
      >?</span>
      {show && createPortal(
        <div
          role="tooltip"
          style={{
            position: 'fixed',
            left: pos.x,
            top: pos.y,
            transform: 'translate(-50%, ' + (pos.below ? '0%' : '-100%') + ')',
            zIndex: 9999,
            maxWidth: 260,
            pointerEvents: 'none',
          }}
          className="px-3 py-2 rounded-lg bg-gray-800 border border-gray-600 shadow-2xl text-xs leading-relaxed text-gray-100 text-left whitespace-normal normal-case font-normal"
        >
          {text}
        </div>,
        document.body
      )}
    </span>
  )
}



function StatCard({ label, value, sub, icon: Icon, color = COLORS.blue, trend, tip }) {
  return (
    <div className="relative overflow-hidden bg-gradient-to-br from-gray-900 to-gray-900/40 rounded-xl p-5 border border-gray-800 hover:border-gray-700 shadow-sm hover:shadow-md transition-all">
      <div className="absolute inset-x-0 top-0 h-0.5" style={{ background: color, opacity: 0.85 }} />
      <div className="flex items-start justify-between mb-2">
        <span className="text-gray-400 text-sm inline-flex items-center">{label}{tip && <InfoTip text={tip} side="bottom" />}</span>
        <Icon size={18} style={{ color }} />
      </div>
      <div className="text-2xl font-bold tracking-tight" style={{ color }}>{value}</div>
      {sub && <div className="text-gray-500 text-xs mt-1">{sub}</div>}
      {trend !== undefined && (
        <div className={`flex items-center gap-1 mt-2 text-xs ${trend >= 0 ? 'text-green-400' : 'text-red-400'}`}>
          {trend >= 0 ? <TrendingUp size={12} /> : <TrendingDown size={12} />}
          {trend >= 0 ? '+' : ''}{isNaN(trend) ? '—' : trend.toFixed(2)}%
        </div>
      )}
    </div>
  )
}

function Badge({ label }) {
  const cls = {
    HIGH:    'bg-green-900/60 text-green-300 border border-green-700',
    MEDIUM:  'bg-yellow-900/60 text-yellow-300 border border-yellow-700',
    LOW:     'bg-gray-800 text-gray-400 border border-gray-700',
    won:     'bg-green-900/60 text-green-300',
    lost:    'bg-red-900/60 text-red-300',
    pending: 'bg-blue-900/60 text-blue-300',
  }
  const tips = {
    HIGH: GLOSSARY.confidence, MEDIUM: GLOSSARY.confidence, LOW: GLOSSARY.confidence,
    won: 'This bet won.', lost: 'This bet lost.', pending: 'Awaiting match result.',
  }
  return (
    <span title={tips[label] || ''} className={`px-2 py-0.5 rounded-md text-xs font-medium cursor-default ${cls[label] || 'bg-gray-800 text-gray-400'}`}>
      {label}
    </span>
  )
}

function EmptyState({ msg, icon: Icon = AlertCircle }) {
  return (
    <div className="flex items-center justify-center h-28 text-gray-600 text-sm">
      <Icon size={15} className="mr-2 shrink-0 opacity-60" /> {msg}
    </div>
  )
}

function Spinner() {
  return (
    <div className="flex items-center justify-center h-24 text-gray-500">
      <RefreshCw size={16} className="animate-spin mr-2" /> Loading…
    </div>
  )
}

function FilterBtn({ label, active, onClick }) {
  return (
    <button
      onClick={onClick}
      className={`px-3 py-1 rounded-full text-xs font-medium transition-all ${
        active ? 'bg-blue-600 text-white shadow-sm' : 'bg-gray-800 text-gray-400 hover:bg-gray-700'
      }`}
    >
      {label}
    </button>
  )
}

// ── Section Navigation ─────────────────────────────────────────────────────────

const SECTIONS = [
  { id: 'overview',    label: 'Overview' },
  { id: 'trading',    label: 'Trading' },
  { id: 'bets',       label: 'Bets' },
  { id: 'clv',        label: 'CLV' },
  { id: 'models',     label: 'Models' },
  { id: 'backtest',   label: 'Backtest' },
  { id: 'predictions', label: 'Predictions' },
]

function SectionNav({ liveEnabled }) {
  const [active, setActive] = useState('overview')

  useEffect(() => {
    const observer = new IntersectionObserver(
      (entries) => {
        entries.forEach(e => { if (e.isIntersecting) setActive(e.target.id) })
      },
      { rootMargin: '-40% 0px -55% 0px' }
    )
    const tabs = liveEnabled ? [{ id: 'live' }, ...SECTIONS] : SECTIONS
    tabs.forEach(s => {
      const el = document.getElementById(s.id)
      if (el) observer.observe(el)
    })
    return () => observer.disconnect()
  }, [liveEnabled])

  const scrollTo = (id) => {
    document.getElementById(id)?.scrollIntoView({ behavior: 'smooth', block: 'start' })
  }

  const tabs = liveEnabled ? [{ id: 'live', label: 'Live Trading' }, ...SECTIONS] : SECTIONS

  return (
    <div className="sticky top-[57px] z-10 border-b border-gray-800 bg-gray-950/95 backdrop-blur">
      <div className="max-w-7xl mx-auto px-6 flex gap-0 overflow-x-auto">
        {tabs.map(s => (
          <button
            key={s.id}
            onClick={() => scrollTo(s.id)}
            className={`px-4 py-2.5 text-xs font-medium whitespace-nowrap transition-all border-b-2 flex items-center gap-1.5 ${
              active === s.id
                ? 'border-blue-500 text-blue-400'
                : 'border-transparent text-gray-500 hover:text-gray-300'
            }`}
          >
            {s.label}
            {s.id === 'live' && (
              <span className="w-1.5 h-1.5 rounded-full bg-green-400 animate-pulse" />
            )}
          </button>
        ))}
      </div>
    </div>
  )
}

// ── Charts ─────────────────────────────────────────────────────────────────────

function PnLChart({ daily }) {
  if (!daily?.length) return <EmptyState msg="No P&L data yet — bets need to settle first" />
  const data = daily.map(d => ({
    date:       d.date?.slice(5),
    pnl:        parseFloat(d.pnl || 0),
    cumulative: parseFloat(d.cumulative_pnl || 0),
  }))
  const minCum  = Math.min(...data.map(d => d.cumulative))
  const positive = minCum >= 0
  const gradColor = positive ? COLORS.green : COLORS.red

  return (
    <ResponsiveContainer width="100%" height={240}>
      <AreaChart data={data}>
        <defs>
          <linearGradient id="cumGrad" x1="0" y1="0" x2="0" y2="1">
            <stop offset="5%"  stopColor={gradColor} stopOpacity={0.25} />
            <stop offset="95%" stopColor={gradColor} stopOpacity={0} />
          </linearGradient>
        </defs>
        <CartesianGrid strokeDasharray="3 3" stroke="#1f2937" />
        <XAxis dataKey="date" tick={{ fill: '#6b7280', fontSize: 11 }} />
        <YAxis tick={{ fill: '#6b7280', fontSize: 11 }} />
        <Tooltip
          contentStyle={{ background: '#111827', border: '1px solid #374151', borderRadius: 8 }}
          labelStyle={{ color: '#9ca3af' }}
          formatter={(v, n) => [`${parseFloat(v) >= 0 ? '+' : ''}${parseFloat(v).toFixed(2)}u`, n]}
        />
        <ReferenceLine y={0} stroke="#374151" />
        <Legend />
        <Area type="monotone" dataKey="cumulative" name="Cumulative P&L"
          stroke={gradColor} strokeWidth={2} fill="url(#cumGrad)" dot={false} />
        <Line type="monotone" dataKey="pnl" name="Daily P&L"
          stroke={COLORS.blue} strokeWidth={1.5} dot={false} strokeDasharray="4 2" />
      </AreaChart>
    </ResponsiveContainer>
  )
}

function EdgeDistChart({ predictions }) {
  if (!predictions?.length) return <EmptyState msg="No predictions yet" />
  const bins = {}
  predictions.forEach(p => {
    const pct = Math.round(parseFloat(p.value_edge || 0) * 100)
    bins[pct] = (bins[pct] || 0) + 1
  })
  const data = Object.entries(bins)
    .sort((a, b) => Number(a[0]) - Number(b[0]))
    .map(([pct, count]) => ({ edge: `${pct}%`, count }))
  return (
    <ResponsiveContainer width="100%" height={200}>
      <BarChart data={data}>
        <CartesianGrid strokeDasharray="3 3" stroke="#1f2937" />
        <XAxis dataKey="edge" tick={{ fill: '#6b7280', fontSize: 11 }} />
        <YAxis tick={{ fill: '#6b7280', fontSize: 11 }} />
        <Tooltip contentStyle={{ background: '#111827', border: '1px solid #374151', borderRadius: 8 }} />
        <Bar dataKey="count" name="Predictions" fill={COLORS.purple} radius={[3, 3, 0, 0]} />
      </BarChart>
    </ResponsiveContainer>
  )
}

// ── Bankroll Card ──────────────────────────────────────────────────────────────

function BankrollCard({ bankroll, lastUpdated, onAction }) {
  const [placing,  setPlacing]  = useState(false)
  const [settling, setSettling] = useState(false)
  const [msg, setMsg] = useState(null)

  useEffect(() => {
    if (!msg) return
    const t = setTimeout(() => setMsg(null), 6000)
    return () => clearTimeout(t)
  }, [msg])

  const handlePlace = async () => {
    setPlacing(true)
    try {
      const res = await triggerAction('/paper/run-placement')
      setMsg(`Placed ${res.placed} bet${res.placed !== 1 ? 's' : ''}`)
      onAction()
    } finally { setPlacing(false) }
  }

  const handleSettle = async () => {
    setSettling(true)
    try {
      const res = await triggerAction('/paper/run-settlement')
      const pnl = parseFloat(res.total_pnl || 0)
      setMsg(`Settled ${res.settled} bet${res.settled !== 1 ? 's' : ''} — P&L: ${pnlStr(pnl)}`)
      onAction()
    } finally { setSettling(false) }
  }

  if (!bankroll) return (
    <div className="bg-gray-900 rounded-xl border border-gray-800 p-5 text-gray-500 text-sm animate-pulse">
      Connecting to API…
    </div>
  )

  const balPct      = safePct(bankroll.current_balance - bankroll.starting_bankroll, bankroll.starting_bankroll)
  const exposurePct = Math.min(safePct(bankroll.today_exposure, bankroll.current_balance * 0.10), 100)

  return (
    <div className="bg-gray-900 rounded-xl border border-blue-800/50 p-5">
      <div className="flex items-center justify-between mb-4 flex-wrap gap-2">
        <h2 className="font-semibold flex items-center gap-2">
          <Zap size={16} className="text-blue-400" /> Paper Trading Bankroll
        </h2>
        <div className="flex items-center gap-3 flex-wrap">
          <LiveDot lastUpdated={lastUpdated} />
          <button onClick={handlePlace} disabled={placing}
            className="px-3 py-1.5 bg-green-700 hover:bg-green-600 disabled:opacity-50 rounded-lg text-xs font-medium transition-colors flex items-center gap-1">
            {placing ? <RefreshCw size={11} className="animate-spin" /> : <TrendingUp size={11} />}
            Place Bets
          </button>
          <button onClick={handleSettle} disabled={settling}
            className="px-3 py-1.5 bg-blue-700 hover:bg-blue-600 disabled:opacity-50 rounded-lg text-xs font-medium transition-colors flex items-center gap-1">
            {settling ? <RefreshCw size={11} className="animate-spin" /> : <CheckCircle size={11} />}
            Settle
          </button>
        </div>
      </div>

      <div className="grid grid-cols-2 md:grid-cols-4 gap-4 mb-4">
        <div>
          <div className="text-xs text-gray-500 mb-1">Current Balance</div>
          <div className="text-2xl font-bold text-white">{fmt(bankroll.current_balance)}u</div>
          <div className={`text-xs mt-0.5 ${balPct >= 0 ? 'text-green-400' : 'text-red-400'}`}>
            {balPct >= 0 ? '+' : ''}{balPct.toFixed(2)}% vs start
          </div>
        </div>
        <div>
          <div className="text-xs text-gray-500 mb-1">Available</div>
          <div className="text-2xl font-bold text-green-400">{fmt(bankroll.available_balance)}u</div>
          <div className="text-xs text-gray-500 mt-0.5">free to bet</div>
        </div>
        <div>
          <div className="text-xs text-gray-500 mb-1">At Risk</div>
          <div className="text-2xl font-bold text-yellow-400">{fmt(bankroll.open_exposure)}u</div>
          <div className="text-xs text-gray-500 mt-0.5">
            {bankroll.open_bet_count} open · {safePct(bankroll.open_exposure, bankroll.current_balance).toFixed(1)}%
          </div>
        </div>
        <div>
          <div className="text-xs text-gray-500 mb-1">Settled P&L</div>
          <div className={`text-2xl font-bold ${bankroll.settled_pnl >= 0 ? 'text-green-400' : 'text-red-400'}`}>
            {pnlStr(bankroll.settled_pnl)}
          </div>
          <div className={`text-xs mt-0.5 ${bankroll.roi_pct >= 0 ? 'text-green-400' : 'text-red-400'}`}>
            ROI: {pnlStr(bankroll.roi_pct, '%')}
          </div>
        </div>
      </div>

      <div className="mb-3">
        <div className="flex justify-between text-xs text-gray-500 mb-1">
          <span>Daily exposure</span>
          <span>{fmt(bankroll.today_exposure)}u / {fmt(bankroll.current_balance * 0.10)}u (10% limit)</span>
        </div>
        <div className="w-full bg-gray-800 rounded-full h-1.5">
          <div
            className={`h-1.5 rounded-full transition-all ${
              exposurePct >= 100 ? 'bg-red-500' : exposurePct >= 70 ? 'bg-yellow-500' : 'bg-green-500'
            }`}
            style={{ width: `${exposurePct}%` }}
          />
        </div>
      </div>

      {msg && (
        <div className="text-xs text-blue-300 bg-blue-900/20 border border-blue-800/40 rounded px-3 py-1.5 flex items-center gap-2">
          <CheckCircle size={12} /> {msg}
        </div>
      )}
    </div>
  )
}

// ── Live Trading Panel ─────────────────────────────────────────────────────────

function LiveTradingPanel({ status, bets, pnlData }) {
  if (!status) return null

  const openBets  = bets?.filter(b => b.status === 'pending')  || []
  const settled   = bets?.filter(b => ['won', 'lost'].includes(b.status)) || []
  const totalPnl  = pnlData?.total_pnl_gbp ?? 0
  const roi       = pnlData?.roi_pct       ?? 0

  return (
    <div id="live" className="scroll-mt-28 bg-gray-900 rounded-xl border border-green-800/50 p-5">
      <div className="flex items-center gap-2 mb-4">
        <span className="w-2 h-2 rounded-full bg-green-400 animate-pulse" />
        <h2 className="font-semibold text-green-400">Live Trading — Betfair Exchange</h2>
        <span className="ml-auto text-xs text-gray-500">
          Bankroll: £{fmt(status.live_bankroll_gbp)} · Max stake: £{fmt(status.live_max_stake_gbp)}
        </span>
      </div>

      <div className="grid grid-cols-2 md:grid-cols-4 gap-3 mb-4">
        <div className="bg-gray-800 rounded-lg p-3">
          <div className="text-xs text-gray-400">Total P&L (£)</div>
          <div className={`text-xl font-bold ${totalPnl >= 0 ? 'text-green-400' : 'text-red-400'}`}>
            {totalPnl >= 0 ? '+' : ''}£{fmt(Math.abs(totalPnl))}
          </div>
          <div className={`text-xs ${roi >= 0 ? 'text-green-500' : 'text-red-500'}`}>
            ROI: {pnlStr(roi, '%')}
          </div>
        </div>
        <div className="bg-gray-800 rounded-lg p-3">
          <div className="text-xs text-gray-400">Open Bets</div>
          <div className="text-xl font-bold text-yellow-400">{openBets.length}</div>
          <div className="text-xs text-gray-500">pending settlement</div>
        </div>
        <div className="bg-gray-800 rounded-lg p-3">
          <div className="text-xs text-gray-400">Settled</div>
          <div className="text-xl font-bold text-white">{settled.length}</div>
          <div className="text-xs text-gray-500">
            {settled.filter(b => b.status === 'won').length}W / {settled.filter(b => b.status === 'lost').length}L
          </div>
        </div>
        <div className="bg-gray-800 rounded-lg p-3">
          <div className="text-xs text-gray-400">Approved Markets</div>
          <div className="text-lg font-bold text-blue-400 capitalize">
            {status.approved_markets?.join(', ') || 'Tennis'}
          </div>
          <div className="text-xs text-gray-500">live only</div>
        </div>
      </div>

      {bets && bets.length > 0 && (
        <div className="overflow-x-auto">
          <table className="w-full text-xs">
            <thead>
              <tr className="text-gray-500 border-b border-gray-700">
                <th className="px-3 py-2 text-left">Selection</th>
                <th className="px-3 py-2 text-center">Odds</th>
                <th className="px-3 py-2 text-center">Stake (£)</th>
                <th className="px-3 py-2 text-center">Status</th>
                <th className="px-3 py-2 text-center">P&L (£)</th>
                <th className="px-3 py-2 text-center">CLV</th>
                <th className="px-3 py-2 text-center">Date</th>
              </tr>
            </thead>
            <tbody>
              {bets.slice(0, 20).map((b, i) => (
                <tr key={i} className="border-t border-gray-800 hover:bg-gray-800/30">
                  <td className="px-3 py-2">
                    <div className="font-medium text-gray-200">{b.selection}</div>
                    <div className="text-gray-500">{b.sport}</div>
                  </td>
                  <td className="px-3 py-2 text-center text-yellow-300 font-mono">{fmt(b.matched_odds)}</td>
                  <td className="px-3 py-2 text-center text-gray-300">£{fmt(b.matched_stake_gbp)}</td>
                  <td className="px-3 py-2 text-center"><Badge label={b.status} /></td>
                  <td className={`px-3 py-2 text-center font-bold font-mono ${b.pnl_gbp != null ? pnlClass(b.pnl_gbp) : 'text-gray-500'}`}>
                    {b.pnl_gbp != null ? `${b.pnl_gbp >= 0 ? '+' : ''}£${fmt(Math.abs(b.pnl_gbp))}` : '—'}
                  </td>
                  <td className={`px-3 py-2 text-center font-mono ${
                    b.clv != null ? (b.clv >= 0 ? 'text-green-400' : 'text-red-400') : 'text-gray-600'
                  }`}>
                    {b.clv != null ? `${b.clv >= 0 ? '+' : ''}${(b.clv * 100).toFixed(2)}%` : '—'}
                  </td>
                  <td className="px-3 py-2 text-center text-gray-500">{b.created_at?.slice(0, 10)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  )
}

// ── Bets Ledger ──────────────────────────────────────────────────────────────

function BetsLedger({ bets, lastUpdated }) {
  const [filter, setFilter] = useState('all')
  if (!bets) return <div className="text-center py-8 text-gray-500 text-sm">Loading bets...</div>

  const tabs = [
    { id: 'all',     label: 'All',  count: bets.length },
    { id: 'pending', label: 'Open', count: bets.filter(b => b.status === 'pending').length },
    { id: 'won',     label: 'Won',  count: bets.filter(b => b.status === 'won').length },
    { id: 'lost',    label: 'Lost', count: bets.filter(b => b.status === 'lost').length },
  ]
  const filtered = filter === 'all' ? bets : bets.filter(b => b.status === filter)

  const fmtDT = (dt) => {
    if (!dt) return '—'
    const d = new Date(dt)
    return d.toLocaleDateString('en-GB', { day: '2-digit', month: 'short' }) +
           ' ' + d.toLocaleTimeString('en-GB', { hour: '2-digit', minute: '2-digit' })
  }
  const fmtDate = (dt) => dt
    ? new Date(dt).toLocaleDateString('en-GB', { day: '2-digit', month: 'short' })
    : '—'

  const statusColor = { won: 'text-green-400', lost: 'text-red-400', pending: 'text-yellow-400' }
  const badgeClass  = {
    won:     'bg-green-500/15 text-green-400 border border-green-500/25',
    lost:    'bg-red-500/15 text-red-400 border border-red-500/25',
    pending: 'bg-yellow-500/15 text-yellow-400 border border-yellow-500/25',
  }
  const confClass = {
    HIGH:   'bg-green-500/15 text-green-400',
    MEDIUM: 'bg-blue-500/15 text-blue-400',
    LOW:    'bg-gray-700 text-gray-400',
  }

  return (
    <div>
      <div className="flex items-center gap-2 mb-4 flex-wrap">
        {tabs.map(t => (
          <button
            key={t.id}
            onClick={() => setFilter(t.id)}
            className={`px-3 py-1 rounded-full text-xs font-medium transition-colors ${
              filter === t.id
                ? 'bg-blue-500/20 text-blue-400 border border-blue-500/30'
                : 'text-gray-500 hover:text-gray-300 border border-transparent'
            }`}
          >
            {t.label}
            <span className="ml-1.5 text-gray-600">{t.count}</span>
          </button>
        ))}
        {lastUpdated && (
          <span className="ml-auto text-xs text-gray-600">
            {new Date(lastUpdated).toLocaleTimeString('en-GB', { hour: '2-digit', minute: '2-digit' })}
          </span>
        )}
      </div>

      {filtered.length === 0 ? (
        <div className="text-center py-10 text-gray-500 text-sm">
          <Target size={20} className="mx-auto mb-2 opacity-40" />
          No bets in this filter
        </div>
      ) : (
        <div className="overflow-x-auto">
          <table className="w-full text-xs min-w-[860px]">
            <thead>
              <tr className="text-gray-500 border-b border-gray-800">
                <th className="text-left pb-2.5 pr-3 font-medium">Match</th>
                <th className="text-left pb-2.5 pr-3 font-medium">Market</th>
                <th className="text-left pb-2.5 pr-3 font-medium">Selection</th>
                <th title={GLOSSARY.odds} className="text-right pb-2.5 pr-3 font-medium">Odds</th>
                <th title="Amount staked on this bet, in units (1u = 1% of bankroll)." className="text-right pb-2.5 pr-3 font-medium">Stake</th>
                <th className="text-left pb-2.5 pr-3 font-medium">Placed</th>
                <th className="text-left pb-2.5 pr-3 font-medium">Match</th>
                <th className="text-left pb-2.5 pr-3 font-medium">Settled</th>
                <th title={GLOSSARY.status} className="text-right pb-2.5 pr-3 font-medium">Status</th>
                <th title={GLOSSARY.pnl} className="text-right pb-2.5 pr-3 font-medium">P&L</th>
                <th title={GLOSSARY.clv} className="text-right pb-2.5 font-medium">CLV</th>
              </tr>
            </thead>
            <tbody>
              {filtered.map(b => {
                const pnl = parseFloat(b.pnl || 0)
                const clv = b.clv_pct != null ? parseFloat(b.clv_pct) : null
                const pnlColor = b.status === 'pending'
                  ? 'text-gray-500'
                  : pnl >= 0 ? 'text-green-400' : 'text-red-400'
                return (
                  <tr key={b.id} className="border-t border-gray-800/50 hover:bg-gray-800/30 transition-colors">
                    <td className="py-3 pr-3">
                      <div className="font-medium text-gray-200">{b.match_label}</div>
                      <div className="text-gray-500 mt-0.5">{b.league ? `${b.league} · ` : ''}{b.sport}</div>
                    </td>
                    <td className="py-3 pr-3 text-gray-400 capitalize">{(b.market || '').replace('_', ' ')}</td>
                    <td className="py-3 pr-3">
                      <span className={`font-medium ${statusColor[b.status] || 'text-gray-300'}`}>
                        {b.selection}
                      </span>
                      {b.confidence && (
                        <span className={`ml-1.5 text-[10px] px-1.5 py-0.5 rounded font-medium ${confClass[b.confidence] || confClass.LOW}`}>
                          {b.confidence}
                        </span>
                      )}
                    </td>
                    <td className="py-3 pr-3 text-right font-mono text-gray-200">
                      {parseFloat(b.odds).toFixed(2)}
                    </td>
                    <td className="py-3 pr-3 text-right text-gray-300">
                      {parseFloat(b.stake_units).toFixed(2)}u
                    </td>
                    <td className="py-3 pr-3 text-gray-400">{fmtDT(b.placed_at)}</td>
                    <td className="py-3 pr-3 text-gray-400">{fmtDate(b.match_date)}</td>
                    <td className="py-3 pr-3 text-gray-400">
                      {b.settled_at
                        ? fmtDT(b.settled_at)
                        : <span className="text-yellow-500/70">Open</span>}
                    </td>
                    <td className="py-3 pr-3 text-right">
                      <span className={`text-[10px] px-2 py-0.5 rounded font-medium border ${badgeClass[b.status]}`}>
                        {b.status === 'pending' ? 'OPEN' : b.status.toUpperCase()}
                      </span>
                    </td>
                    <td className={`py-3 pr-3 text-right font-bold ${pnlColor}`}>
                      {b.status === 'pending'
                        ? '—'
                        : `${pnl >= 0 ? '+' : ''}${pnl.toFixed(2)}u`}
                    </td>
                    <td className="py-3 text-right">
                      {clv != null ? (
                        <span className={clv >= 0 ? 'text-green-400' : 'text-red-400'}>
                          {clv >= 0 ? '+' : ''}{clv.toFixed(2)}%
                        </span>
                      ) : <span className="text-gray-700">—</span>}
                    </td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
      )}
    </div>
  )
}

// ── Live Activity Feed ─────────────────────────────────────────────────────────

function LiveActivityFeed({ entries, lastUpdated }) {
  const [newIds, setNewIds] = useState(new Set())
  const seenRef = useRef(new Set())

  useEffect(() => {
    if (!entries?.length) return
    const fresh = entries.slice(0, 10).filter(e => !seenRef.current.has(e.id)).map(e => e.id)
    if (fresh.length > 0) {
      fresh.forEach(id => seenRef.current.add(id))
      setNewIds(new Set(fresh))
      const t = setTimeout(() => setNewIds(new Set()), 3000)
      return () => clearTimeout(t)
    }
  }, [entries])

  if (!entries?.length) return <EmptyState msg="No trading activity yet — run placement to start" icon={Clock} />

  return (
    <div className="space-y-1.5 max-h-80 overflow-y-auto pr-1">
      {entries.slice(0, 20).map((e, i) => {
        const isNew = newIds.has(e.id)
        const details = typeof e.details === 'string'
          ? (() => { try { return JSON.parse(e.details) } catch { return {} } })()
          : (e.details || {})

        const isWon   = e.action === 'SETTLE_WON'
        const isLost  = e.action === 'SETTLE_LOST'
        const isPlace = e.action === 'PLACE'
        const isFlag  = e.action === 'FLAG_UNRESOLVED'

        const icon     = isWon ? '✅' : isLost ? '❌' : isPlace ? '🎯' : isFlag ? '⚠️' : '•'
        const label    = isWon ? 'WON' : isLost ? 'LOST' : isPlace ? 'PLACED' : isFlag ? 'UNRESOLVED' : e.action
        const labelCls = isWon ? 'text-green-400' : isLost ? 'text-red-400' : isPlace ? 'text-blue-300' : 'text-yellow-400'

        const sel   = e.selection || details.selection || '—'
        const odds  = e.odds        ? `@ ${parseFloat(e.odds).toFixed(2)}`       : ''
        const stake = e.stake_units ? `${parseFloat(e.stake_units).toFixed(2)}u` : ''
        const edge  = details.edge  != null ? `${(details.edge * 100).toFixed(1)}% edge` : ''
        const pnl   = details.pnl   != null
          ? <span className={pnlClass(details.pnl)}>{pnlStr(details.pnl)}</span>
          : null
        const time  = e.created_at?.slice(11, 16) || ''

        return (
          <div key={e.id ?? i}
            className={`flex items-start gap-3 px-3 py-2 rounded-lg border transition-all duration-700 ${
              isNew
                ? 'border-blue-500 bg-blue-900/20 shadow-sm shadow-blue-900'
                : 'border-gray-800 bg-gray-900/50 hover:bg-gray-800/30'
            }`}>
            <span className="text-base mt-0.5 shrink-0">{icon}</span>
            <div className="flex-1 min-w-0">
              <div className="flex items-baseline gap-2 flex-wrap">
                <span className={`text-xs font-bold ${labelCls}`}>{label}</span>
                <span className="text-sm font-medium text-white truncate">{sel}</span>
                {odds  && <span className="text-xs text-yellow-300">{odds}</span>}
                {stake && <span className="text-xs text-gray-400">{stake}</span>}
                {pnl}
              </div>
              <div className="text-xs text-gray-500 mt-0.5 flex gap-2">
                <span>{e.sport?.toUpperCase()}</span>
                {edge && <span className="text-green-600">{edge}</span>}
                {e.bookmaker && <span>{e.bookmaker}</span>}
              </div>
            </div>
            <span className="text-xs text-gray-600 shrink-0 pt-0.5">{time}</span>
          </div>
        )
      })}
    </div>
  )
}

// ── Open Bets Table ────────────────────────────────────────────────────────────

function OpenBetsTable({ bets }) {
  if (!bets?.length) return (
    <div className="text-center py-8 text-gray-500 text-sm">
      <Clock size={20} className="mx-auto mb-2 opacity-50" />
      No open bets — click Place Bets to find value bets
    </div>
  )
  return (
    <div className="overflow-x-auto">
      <table className="w-full text-sm">
        <thead>
          <tr className="text-gray-400 text-xs border-b border-gray-800">
            <th className="text-left px-3 py-2">Match</th>
            <th className="text-left px-3 py-2">Selection</th>
            <th className="text-center px-3 py-2">Odds</th>
            <th className="text-center px-3 py-2">Stake</th>
            <th className="text-center px-3 py-2">To Win</th>
            <th className="text-center px-3 py-2">Edge</th>
            <th className="text-center px-3 py-2">Conf</th>
            <th className="text-center px-3 py-2">Status</th>
            <th className="text-center px-3 py-2">Kickoff</th>
          </tr>
        </thead>
        <tbody>
          {bets.map((b, i) => {
            const matchLabel = b.sport === 'tennis'
              ? `${b.player1 || '?'} vs ${b.player2 || '?'}`
              : `${b.home_team || '?'} vs ${b.away_team || '?'}`
            const toWin = (parseFloat(b.stake_units) * (parseFloat(b.odds) - 1)).toFixed(2)
            const edge  = b.value_edge ? `+${(parseFloat(b.value_edge) * 100).toFixed(1)}%` : '—'
            return (
              <tr key={i} className="border-t border-gray-800 hover:bg-gray-800/30 transition-colors">
                <td className="px-3 py-2">
                  <div className="text-xs font-medium text-gray-200">{matchLabel}</div>
                  <div className="text-xs text-gray-500">{b.league} · {b.sport}</div>
                </td>
                <td className="px-3 py-2 font-medium text-white text-xs">{b.selection}</td>
                <td className="px-3 py-2 text-center text-xs text-yellow-300 font-bold">{parseFloat(b.odds).toFixed(2)}</td>
                <td className="px-3 py-2 text-center text-xs text-gray-300">{parseFloat(b.stake_units).toFixed(2)}u</td>
                <td className="px-3 py-2 text-center text-xs text-green-400 font-medium">+{toWin}u</td>
                <td className="px-3 py-2 text-center text-xs text-green-300">{edge}</td>
                <td className="px-3 py-2 text-center"><Badge label={b.confidence} /></td>
                <td className="px-3 py-2 text-center">
                  {b.market_status === 'approved'
                    ? <span className="text-xs bg-green-900/50 text-green-300 px-2 py-0.5 rounded border border-green-800">LIVE</span>
                    : <span className="text-xs bg-yellow-900/50 text-yellow-300 px-2 py-0.5 rounded border border-yellow-800">TRACKING</span>
                  }
                </td>
                <td className="px-3 py-2 text-center text-xs text-gray-500">
                  {b.match_date?.slice(5, 16)?.replace('T', ' ')}
                </td>
              </tr>
            )
          })}
        </tbody>
      </table>
    </div>
  )
}

// ── Predictions ────────────────────────────────────────────────────────────────

function PredictionRow({ p }) {
  const matchLabel = p.sport === 'tennis'
    ? `${p.player1 || '?'} vs ${p.player2 || '?'}`
    : `${p.home_team || '?'} vs ${p.away_team || '?'}`
  const edge     = (parseFloat(p.value_edge  || 0) * 100).toFixed(1)
  const modelPct = (parseFloat(p.predicted_prob || 0) * 100).toFixed(1)
  const mktPct   = (parseFloat(p.implied_prob  || 0) * 100).toFixed(1)
  const stake    = (parseFloat(p.recommended_stake_pct || 0) * 100).toFixed(2)
  const sColor   = SPORT_COLORS[p.sport] || COLORS.gray
  return (
    <tr className="border-t border-gray-800 hover:bg-gray-800/40 transition-colors">
      <td className="px-4 py-3">
        <div className="font-medium text-sm text-gray-200">{matchLabel}</div>
        <div className="text-xs text-gray-500 flex items-center gap-1.5">
          <span className="w-1.5 h-1.5 rounded-full shrink-0" style={{ background: sColor }} />
          {p.league} · {p.sport}
        </div>
        <div className="text-xs text-gray-600">{p.match_date?.slice(0, 16)?.replace('T', ' ')}</div>
      </td>
      <td className="px-4 py-3">
        <div className="text-sm font-semibold text-white">{p.selection}</div>
        <div className="text-xs text-gray-400">@ {parseFloat(p.best_odds || 0).toFixed(2)}</div>
        <div className="text-xs text-gray-500">{p.bookmaker}</div>
      </td>
      <td className="px-4 py-3 text-center">
        <div className="text-sm font-bold text-green-400">+{edge}%</div>
        <div className="text-xs text-gray-500">{modelPct}% vs {mktPct}%</div>
      </td>
      <td className="px-4 py-3 text-center">
        <div className="mb-1"><Badge label={p.confidence} /></div>
        {p.market_status === 'approved'
          ? <span className="text-xs bg-green-900/50 text-green-300 px-1.5 py-0.5 rounded border border-green-800">LIVE</span>
          : <span className="text-xs bg-yellow-900/50 text-yellow-300 px-1.5 py-0.5 rounded border border-yellow-800">TRACKING</span>
        }
      </td>
      <td className="px-4 py-3 text-center text-sm text-purple-300 font-medium">{stake}%</td>
    </tr>
  )
}

// ── Backtest Section ───────────────────────────────────────────────────────────

function SigBadge({ sig, pValue }) {
  if (sig) return <span className="text-xs font-bold text-green-400">✓ p={pValue}</span>
  if (pValue < 0.15) return <span className="text-xs font-bold text-yellow-400">~ p={pValue}</span>
  return <span className="text-xs text-gray-500">p={pValue}</span>
}

function BacktestMarketRow({ label, d, biased }) {
  if (!d) return null
  return (
    <tr className="border-t border-gray-800">
      <td className="px-3 py-2 text-sm text-gray-300">
        {label}
        {biased && <span className="ml-1 text-xs text-red-400 font-normal">(biased)</span>}
      </td>
      <td className="px-3 py-2 text-center text-sm">{d.n}</td>
      <td className="px-3 py-2 text-center text-sm">{d.win_rate}%</td>
      <td className="px-3 py-2 text-center text-xs text-gray-500">{d.break_even_rate}%</td>
      <td className={`px-3 py-2 text-center text-sm font-bold ${d.roi >= 0 ? 'text-green-400' : 'text-red-400'}`}>
        {d.roi >= 0 ? '+' : ''}{d.roi}%
      </td>
      <td className="px-3 py-2 text-center"><SigBadge sig={d.significant} pValue={d.p_value} /></td>
      <td className="px-3 py-2 text-center text-xs text-gray-500">
        {d.significant ? '—' : `${Math.min(d.n_needed, 9999).toLocaleString()}`}
      </td>
    </tr>
  )
}

function BacktestSection({ data }) {
  const [activeWindow, setActiveWindow] = useState(null)
  const windows = data ? Object.keys(data) : []

  // Resolve active window: prefer saved, fall back to first key
  const resolvedWindow = (activeWindow && windows.includes(activeWindow))
    ? activeWindow
    : (windows[0] || null)
  const current = resolvedWindow ? data[resolvedWindow] : null

  if (!data || windows.length === 0 || !current) return null

  const bm       = current.by_market || {}
  const unbiased = current.unbiased  || {}

  return (
    <div id="backtest" className="scroll-mt-28 bg-gray-900 rounded-xl border border-gray-800 p-5">
      <div className="flex items-center justify-between mb-4 flex-wrap gap-2">
        <h2 className="font-semibold flex items-center gap-2">
          <BarChart2 size={16} className="text-blue-400" />
          Walk-Forward Backtest Results
          <span className="text-xs text-gray-500 font-normal">(zero data leakage)</span>
        </h2>
        <div className="flex gap-2">
          {windows.map(w => (
            <FilterBtn key={w} label={data[w].window} active={resolvedWindow === w}
              onClick={() => setActiveWindow(w)} />
          ))}
        </div>
      </div>

      <div className="grid grid-cols-2 md:grid-cols-4 gap-3 mb-5">
        <div className="bg-gray-800 rounded-lg p-3">
          <div className="text-xs text-gray-400">Total Bets</div>
          <div className="text-xl font-bold text-white">{current.total_bets}</div>
          <div className="text-xs text-gray-500">unbiased: {unbiased.n || 0}</div>
        </div>
        <div className="bg-gray-800 rounded-lg p-3">
          <div className="text-xs text-gray-400">Bankroll Yield</div>
          <div className={`text-xl font-bold ${current.yield_pct >= 0 ? 'text-green-400' : 'text-red-400'}`}>
            {current.yield_pct >= 0 ? '+' : ''}{current.yield_pct}%
          </div>
          <div className="text-xs text-gray-500">€{current.final_bankroll} final</div>
        </div>
        <div className="bg-gray-800 rounded-lg p-3">
          <div className="text-xs text-gray-400">Unbiased ROI</div>
          <div className={`text-xl font-bold ${(unbiased.roi || 0) >= 0 ? 'text-green-400' : 'text-red-400'}`}>
            {(unbiased.roi || 0) >= 0 ? '+' : ''}{unbiased.roi || 0}%
          </div>
          <div className="text-xs text-gray-500">Soccer + CS2</div>
        </div>
        <div className="bg-gray-800 rounded-lg p-3">
          <div className="text-xs text-gray-400">Significance</div>
          <div className={`text-xl font-bold ${unbiased.significant ? 'text-green-400' : 'text-yellow-400'}`}>
            {unbiased.significant ? 'PROVEN' : 'BUILDING'}
          </div>
          <div className="text-xs text-gray-500">
            {unbiased.significant
              ? `p=${unbiased.p_value}`
              : `need ${Math.max(0, (unbiased.n_needed || 9999) - (unbiased.n || 0)).toLocaleString()} more`
            }
          </div>
        </div>
      </div>

      {current.curve?.length > 0 && (
        <div className="mb-5">
          <div className="text-xs text-gray-400 mb-2">Monthly Bankroll Curve (€)</div>
          <ResponsiveContainer width="100%" height={120}>
            <AreaChart data={current.curve} margin={{ top: 4, right: 4, bottom: 0, left: 0 }}>
              <defs>
                <linearGradient id="btGrad" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="5%"  stopColor={COLORS.blue} stopOpacity={0.25} />
                  <stop offset="95%" stopColor={COLORS.blue} stopOpacity={0} />
                </linearGradient>
              </defs>
              <CartesianGrid strokeDasharray="3 3" stroke="#374151" />
              <XAxis dataKey="month" tick={{ fill: '#9ca3af', fontSize: 10 }} tickFormatter={v => v.slice(2)} />
              <YAxis tick={{ fill: '#9ca3af', fontSize: 10 }} width={45} />
              <Tooltip
                contentStyle={{ background: '#1f2937', border: '1px solid #374151', borderRadius: 8, fontSize: 12 }}
                formatter={v => [`€${v}`, 'Bankroll']}
              />
              <ReferenceLine y={100} stroke="#4b5563" strokeDasharray="3 3" />
              <Area type="monotone" dataKey="bankroll" stroke={COLORS.blue} strokeWidth={2}
                fill="url(#btGrad)" dot={false} />
            </AreaChart>
          </ResponsiveContainer>
        </div>
      )}

      <div className="text-xs text-gray-400 mb-2">Per-Market Statistical Significance</div>
      <div className="overflow-x-auto">
        <table className="w-full text-xs">
          <thead>
            <tr className="text-gray-500 border-b border-gray-700">
              <th className="px-3 py-2 text-left">Market</th>
              <th className="px-3 py-2 text-center">Bets</th>
              <th className="px-3 py-2 text-center">Win Rate</th>
              <th className="px-3 py-2 text-center">Break-Even</th>
              <th className="px-3 py-2 text-center">ROI</th>
              <th className="px-3 py-2 text-center">Significance</th>
              <th className="px-3 py-2 text-center">Bets Needed</th>
            </tr>
          </thead>
          <tbody>
            <BacktestMarketRow label="Soccer H2H" d={bm.soccer_h2h} />
            <BacktestMarketRow label="Tennis H2H" d={bm.tennis} />
            <BacktestMarketRow label="CS2 H2H"    d={bm.cs2} biased />
            <tr className="border-t-2 border-gray-600 bg-gray-800/50">
              <td className="px-3 py-2 text-sm font-bold text-white">Unbiased Total</td>
              <td className="px-3 py-2 text-center text-sm font-bold">{unbiased.n || 0}</td>
              <td className="px-3 py-2 text-center text-sm">{unbiased.win_rate || '—'}%</td>
              <td className="px-3 py-2 text-center text-xs text-gray-500">{unbiased.break_even_rate || '—'}%</td>
              <td className={`px-3 py-2 text-center text-sm font-bold ${(unbiased.roi || 0) >= 0 ? 'text-green-400' : 'text-red-400'}`}>
                {(unbiased.roi || 0) >= 0 ? '+' : ''}{unbiased.roi || 0}%
              </td>
              <td className="px-3 py-2 text-center">
                <SigBadge sig={unbiased.significant} pValue={unbiased.p_value} />
              </td>
              <td className="px-3 py-2 text-center text-xs text-gray-500">
                {unbiased.significant ? '—' : Math.max(0, (unbiased.n_needed || 9999) - (unbiased.n || 0)).toLocaleString()}
              </td>
            </tr>
          </tbody>
        </table>
      </div>
      <div className="mt-3 text-xs text-gray-600">
        BEW = break-even win rate (1/avg odds). CS2 marked biased — player1=winner in training data.
        Significance: one-sided z-test vs break-even, α=0.05.
      </div>
    </div>
  )
}

// ── Model KPI Section ──────────────────────────────────────────────────────────

function FeatureImportanceChart({ features }) {
  if (!features?.length) return <div className="text-xs text-gray-600">No data</div>
  return (
    <ResponsiveContainer width="100%" height={180}>
      <BarChart data={features.slice(0, 10)} layout="vertical" margin={{ top: 0, right: 8, bottom: 0, left: 4 }}>
        <XAxis type="number" tick={{ fill: '#9ca3af', fontSize: 10 }} />
        <YAxis type="category" dataKey="feature" width={120}
          tick={{ fill: '#9ca3af', fontSize: 10 }}
          tickFormatter={v => v.length > 16 ? v.slice(0, 16) + '…' : v} />
        <Tooltip
          contentStyle={{ background: '#1f2937', border: '1px solid #374151', borderRadius: 8, fontSize: 11 }}
          formatter={v => [v.toFixed(4), 'Importance']}
        />
        <Bar dataKey="importance" fill={COLORS.blue} radius={[0, 3, 3, 0]} />
      </BarChart>
    </ResponsiveContainer>
  )
}

function ModelTrendChart({ history }) {
  if (!history?.length) return <div className="text-xs text-gray-600 py-4">No history yet</div>
  const data = [...history].reverse()
  return (
    <ResponsiveContainer width="100%" height={100}>
      <LineChart data={data} margin={{ top: 4, right: 4, bottom: 0, left: 0 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="#374151" />
        <XAxis dataKey="version" tick={false} />
        <YAxis domain={['auto', 'auto']} tick={{ fill: '#9ca3af', fontSize: 10 }} width={40} />
        <Tooltip
          contentStyle={{ background: '#1f2937', border: '1px solid #374151', borderRadius: 8, fontSize: 11 }}
          labelFormatter={v => `Run ${v}`}
        />
        <Line type="monotone" dataKey="auc"      stroke={COLORS.yellow} strokeWidth={2} dot={false} name="AUC" />
        <Line type="monotone" dataKey="accuracy" stroke={COLORS.green}  strokeWidth={2} dot={false} name="Accuracy" />
      </LineChart>
    </ResponsiveContainer>
  )
}

function SplitMetricsRow({ label, m }) {
  if (!m) return null
  return (
    <tr className="border-t border-gray-800 text-xs">
      <td className="px-3 py-1.5 text-gray-400">{label}</td>
      <td className="px-3 py-1.5 text-center text-green-400 font-mono">{(m.accuracy * 100).toFixed(1)}%</td>
      <td className="px-3 py-1.5 text-center text-yellow-400 font-mono">{(m.roc_auc * 100).toFixed(1)}%</td>
      <td className="px-3 py-1.5 text-center text-blue-400 font-mono">{m.logloss?.toFixed(4)}</td>
      <td className="px-3 py-1.5 text-center text-purple-400 font-mono">{m.calibration_error?.toFixed(4)}</td>
      <td className="px-3 py-1.5 text-center text-gray-500 font-mono">{m.brier_score?.toFixed(4)}</td>
    </tr>
  )
}

function CalibrationChart({ confBins }) {
  if (!confBins || Object.keys(confBins).length === 0)
    return <div className="text-xs text-gray-600">No calibration data</div>

  const data = Object.entries(confBins).map(([bucket, v]) => ({
    bucket,
    accuracy: parseFloat((v.accuracy * 100).toFixed(1)),
    avg_conf: parseFloat((v.avg_conf  * 100).toFixed(1)),
    n: v.n,
  }))

  const CustomDot = ({ cx, cy, payload }) => {
    const gap  = Math.abs(payload.accuracy - payload.avg_conf)
    const fill = gap <= 5 ? '#10b981' : gap <= 12 ? '#f59e0b' : '#ef4444'
    return <circle cx={cx} cy={cy} r={4} fill={fill} stroke="none" />
  }

  return (
    <ResponsiveContainer width="100%" height={160}>
      <LineChart data={data} margin={{ top: 4, right: 8, bottom: 20, left: 0 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="#1f2937" />
        <XAxis dataKey="bucket" tick={{ fill: '#6b7280', fontSize: 9 }} angle={-35} textAnchor="end" />
        <YAxis domain={[0, 100]} tick={{ fill: '#6b7280', fontSize: 9 }} tickFormatter={v => `${v}%`} width={32} />
        <Tooltip
          contentStyle={{ background: '#111827', border: '1px solid #374151', borderRadius: 6 }}
          labelStyle={{ color: '#9ca3af', fontSize: 10 }}
          formatter={(val, name) => [`${val}%`, name === 'accuracy' ? 'Actual accuracy' : 'Avg confidence']}
        />
        <Line type="monotone" dataKey="avg_conf" stroke="#374151" strokeDasharray="4 2" dot={false} strokeWidth={1} />
        <Line type="monotone" dataKey="accuracy" stroke={COLORS.blue} strokeWidth={2} dot={<CustomDot />} name="accuracy" />
      </LineChart>
    </ResponsiveContainer>
  )
}

function PerClassMetricsTable({ perClass }) {
  if (!perClass || Object.keys(perClass).length === 0) return null
  const color = v => v >= 0.65 ? 'text-green-400' : v >= 0.50 ? 'text-yellow-400' : 'text-red-400'
  return (
    <table className="w-full text-xs mt-1">
      <thead>
        <tr className="text-gray-500 border-b border-gray-700">
          <th className="px-2 py-1 text-left">Class</th>
          <th className="px-2 py-1 text-center">Precision</th>
          <th className="px-2 py-1 text-center">Recall</th>
          <th className="px-2 py-1 text-center">F1</th>
          <th className="px-2 py-1 text-center text-gray-600">N</th>
        </tr>
      </thead>
      <tbody>
        {Object.entries(perClass).map(([cls, v]) => (
          <tr key={cls} className="border-t border-gray-800">
            <td className="px-2 py-1 capitalize text-gray-300">{cls}</td>
            <td className={`px-2 py-1 text-center font-mono ${color(v.precision)}`}>{(v.precision * 100).toFixed(1)}%</td>
            <td className={`px-2 py-1 text-center font-mono ${color(v.recall)}`}>{(v.recall * 100).toFixed(1)}%</td>
            <td className={`px-2 py-1 text-center font-mono ${color(v.f1)}`}>{(v.f1 * 100).toFixed(1)}%</td>
            <td className="px-2 py-1 text-center font-mono text-gray-600">{v.support?.toLocaleString()}</td>
          </tr>
        ))}
      </tbody>
    </table>
  )
}

function ModelKPISection({ modelData, historyBySport }) {
  const [selected, setSelected] = useState(null)
  const DISABLED_MK  = ['cs2', 'cs2_maps', 'soccer_btts', 'soccer_ou']  // dead: no market / no edge — hidden
  const latest       = (modelData || []).filter(m => !DISABLED_MK.includes(m.sport))
  const coreSports   = ['tennis', 'cricket', 'soccer']
  const BET_AUC      = 0.62  // bet-eligibility floor (matches backend MIN_BET_AUC)
  const eligible     = (m) => parseFloat(m.roc_auc) >= BET_AUC
  const coreModels   = latest.filter(m => coreSports.includes(m.sport))
  const leagueModels = latest.filter(m => !coreSports.includes(m.sport))
  const activeModel  = selected ? latest.find(m => m.sport === selected) : coreModels[0]

  if (latest.length === 0) return null

  let splitParsed = null
  if (activeModel?.split_metrics) {
    try {
      splitParsed = typeof activeModel.split_metrics === 'string'
        ? JSON.parse(activeModel.split_metrics)
        : activeModel.split_metrics
    } catch (_) {}
  }

  const sportHistory = historyBySport?.[activeModel?.sport] || []

  // AUC trend: positive = improving
  const trendFor = (sport) => {
    const h = historyBySport?.[sport] || []
    if (h.length < 2) return null
    return parseFloat(h[0].roc_auc) - parseFloat(h[1].roc_auc)
  }

  return (
    <div className="space-y-4">
      <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
        {coreModels.map(m => {
          const color    = SPORT_COLORS[m.sport] || COLORS.gray
          const isActive = (selected || coreModels[0]?.sport) === m.sport
          const trend    = trendFor(m.sport)
          return (
            <button key={m.sport} onClick={() => setSelected(m.sport)}
              className={`text-left bg-gray-900 rounded-xl border p-4 transition-all ${
                isActive ? 'border-blue-500 bg-gray-800' : 'border-gray-800 hover:border-gray-600'
              }`}>
              <div className="flex items-center justify-between mb-2">
                <span className="flex items-center gap-1.5">
                  <span className="text-xs text-gray-400 capitalize font-medium">{m.sport}</span>
                  <span title={eligible(m) ? 'AUC \u2265 0.62 \u2014 bet-eligible' : 'AUC < 0.62 \u2014 excluded from betting'}
                    className={'text-[9px] font-bold px-1.5 py-0.5 rounded border ' + (eligible(m)
                      ? 'bg-green-900/60 text-green-300 border-green-700'
                      : 'bg-gray-800 text-gray-500 border-gray-700')}>
                    {eligible(m) ? 'BETTING' : 'OFF'}
                  </span>
                </span>
                <div className="flex items-center gap-1.5">
                  {trend !== null && (
                    <span className={`text-xs font-bold ${trend >= 0 ? 'text-green-400' : 'text-red-400'}`}>
                      {trend >= 0 ? '↑' : '↓'}
                    </span>
                  )}
                  <span className="text-xs text-gray-600">v{m.version}</span>
                </div>
              </div>
              <div className="grid grid-cols-2 gap-2">
                <div>
                  <div className="text-xs text-gray-500 inline-flex items-center justify-center">AUC<InfoTip text={GLOSSARY.auc} /></div>
                  <div className="text-lg font-bold" style={{ color }}>
                    {(parseFloat(m.roc_auc) * 100).toFixed(1)}%
                  </div>
                </div>
                <div>
                  <div className="text-xs text-gray-500 inline-flex items-center justify-center">Accuracy<InfoTip text={GLOSSARY.accuracy} /></div>
                  <div className="text-lg font-bold text-green-400">
                    {(parseFloat(m.accuracy) * 100).toFixed(1)}%
                  </div>
                </div>
                <div>
                  <div className="text-xs text-gray-500">Cal. Error</div>
                  <div className="text-sm font-mono text-purple-400">
                    {parseFloat(m.calibration_score).toFixed(4)}
                  </div>
                </div>
                <div>
                  <div className="text-xs text-gray-500">Samples</div>
                  <div className="text-sm font-mono text-gray-300">
                    {(m.training_samples || 0).toLocaleString()}
                  </div>
                </div>
              </div>
            </button>
          )
        })}
      </div>

      {activeModel && (
        <div className="bg-gray-900 rounded-xl border border-gray-800 p-5">
          <div className="flex items-center justify-between mb-4">
            <h3 className="font-semibold flex items-center gap-2">
              <FlaskConical size={15} className="text-blue-400" />
              {activeModel.sport} — Train / Val / Test Split
              <span className="text-xs text-gray-500 font-normal">v{activeModel.version}</span>
            </h3>
            <a href={`http://${window.location.hostname}:5001`} target="_blank" rel="noreferrer"
              className="flex items-center gap-1.5 text-xs text-blue-400 hover:text-blue-300 transition-colors">
              <ExternalLink size={12} /> MLflow UI
            </a>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-5 mb-5">
            <div>
              <div className="text-xs text-gray-400 mb-2">Performance by Split</div>
              <table className="w-full text-xs">
                <thead>
                  <tr className="text-gray-500 border-b border-gray-700">
                    <th className="px-3 py-1.5 text-left">Split</th>
                    <th title={GLOSSARY.accuracy} className="px-3 py-1.5 text-center">Accuracy</th>
                    <th title={GLOSSARY.auc} className="px-3 py-1.5 text-center">AUC</th>
                    <th title={GLOSSARY.logloss} className="px-3 py-1.5 text-center">Log Loss</th>
                    <th className="px-3 py-1.5 text-center">Cal. Err</th>
                    <th title={GLOSSARY.brier} className="px-3 py-1.5 text-center">Brier</th>
                  </tr>
                </thead>
                <tbody>
                  {splitParsed ? (
                    <>
                      <SplitMetricsRow label="Train" m={splitParsed.train} />
                      <SplitMetricsRow label="Val"   m={splitParsed.val} />
                      <SplitMetricsRow label="Test"  m={splitParsed.test} />
                    </>
                  ) : (
                    <tr><td colSpan={6} className="px-3 py-2 text-gray-600 text-xs">No split data</td></tr>
                  )}
                </tbody>
              </table>
              <div className="mt-4">
                <div className="text-xs text-gray-400 mb-1">AUC + Accuracy ({sportHistory.length} runs)</div>
                <ModelTrendChart history={sportHistory} />
              </div>
            </div>
            <div>
              <div className="text-xs text-gray-400 mb-2">Top Feature Importances</div>
              <FeatureImportanceChart features={activeModel.top_features} />
            </div>
          </div>

          {(() => {
            const testM    = splitParsed?.test
            const confBins = testM?.conf_bins
            const perClass = testM?.per_class
            const hcAcc    = testM?.hc_accuracy
            const hcN      = testM?.hc_n
            if (!confBins && !perClass) return null
            return (
              <div className="grid grid-cols-1 lg:grid-cols-2 gap-5 border-t border-gray-800 pt-5">
                <div>
                  <div className="flex items-center justify-between mb-2">
                    <div className="text-xs text-gray-400">Confidence Calibration (test set)</div>
                    {hcAcc != null && (
                      <div className="text-xs bg-gray-800 border border-gray-700 rounded px-2 py-0.5">
                        <span className="text-gray-500">≥65% conf: </span>
                        <span className={`font-mono font-bold ${hcAcc >= 0.65 ? 'text-green-400' : hcAcc >= 0.55 ? 'text-yellow-400' : 'text-red-400'}`}>
                          {(hcAcc * 100).toFixed(1)}%
                        </span>
                        <span className="text-gray-600 ml-1">({hcN} bets)</span>
                      </div>
                    )}
                  </div>
                  <div className="text-xs text-gray-600 mb-2">
                    Blue = actual accuracy · Dashed = avg confidence ·
                    <span className="text-green-500"> green</span>/
                    <span className="text-yellow-500">yellow</span>/
                    <span className="text-red-500">red</span> = calibration gap
                  </div>
                  <CalibrationChart confBins={confBins} />
                </div>
                <div>
                  <div className="text-xs text-gray-400 mb-2">Per-Class Metrics (test set)</div>
                  <PerClassMetricsTable perClass={perClass} />
                  {perClass && (
                    <div className="mt-3 text-xs text-gray-600 space-y-0.5">
                      <div>Precision: fraction of predicted class that is correct</div>
                      <div>Recall: fraction of actual class the model catches</div>
                      <div>F1: harmonic mean — penalises one-sided predictions</div>
                    </div>
                  )}
                </div>
              </div>
            )
          })()}
        </div>
      )}

      {leagueModels.length > 0 && (
        <div className="bg-gray-900 rounded-xl border border-gray-800 p-4">
          <h3 className="text-sm font-semibold mb-3 flex items-center gap-2">
            <GitBranch size={14} className="text-green-400" />
            Per-League Models ({leagueModels.length})
          </h3>
          <div className="overflow-x-auto">
            <table className="w-full text-xs">
              <thead>
                <tr className="text-gray-500 border-b border-gray-700">
                  <th className="px-3 py-1.5 text-left">League</th>
                  <th title={GLOSSARY.auc} className="px-3 py-1.5 text-center">AUC</th>
                  <th title={GLOSSARY.accuracy} className="px-3 py-1.5 text-center">Accuracy</th>
                  <th className="px-3 py-1.5 text-center">Cal. Error</th>
                  <th className="px-3 py-1.5 text-center">Samples</th>
                  <th className="px-3 py-1.5 text-center">Version</th>
                  <th title="Bet-eligible when model AUC >= 0.62 (else excluded as too close to a coin flip)" className="px-3 py-1.5 text-center">Status</th>
                </tr>
              </thead>
              <tbody>
                {leagueModels
                  .sort((a, b) => parseFloat(b.roc_auc) - parseFloat(a.roc_auc))
                  .map(m => (
                    <tr key={m.sport} className={eligible(m) ? 'border-t border-gray-800' : 'border-t border-gray-800 opacity-45'}>
                      <td className="px-3 py-1.5 text-gray-300">{m.sport.replace('soccer_', '').replace(/_/g, ' ')}</td>
                      <td className="px-3 py-1.5 text-center text-yellow-400 font-mono">{(parseFloat(m.roc_auc) * 100).toFixed(1)}%</td>
                      <td className="px-3 py-1.5 text-center text-green-400 font-mono">{(parseFloat(m.accuracy) * 100).toFixed(1)}%</td>
                      <td className="px-3 py-1.5 text-center text-purple-400 font-mono">{parseFloat(m.calibration_score).toFixed(4)}</td>
                      <td className="px-3 py-1.5 text-center text-gray-400">{(m.training_samples || 0).toLocaleString()}</td>
                      <td className="px-3 py-1.5 text-center text-gray-600">{m.version}</td>
                      <td className="px-3 py-1.5 text-center">
                        <span className={'text-[9px] font-bold px-1.5 py-0.5 rounded border ' + (eligible(m)
                          ? 'bg-green-900/60 text-green-300 border-green-700'
                          : 'bg-gray-800 text-gray-500 border-gray-700')}>
                          {eligible(m) ? 'BETTING' : 'OFF'}
                        </span>
                      </td>
                    </tr>
                  ))
                }
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  )
}


// ── CLV Panel ──────────────────────────────────────────────────────────────────

function CLVTrendChart({ daily }) {
  if (!daily?.length) return <EmptyState msg="No CLV data yet — bets need to settle first" />
  const data = daily.map(d => ({ date: String(d.date || '').slice(5), clv: parseFloat(d.avg_clv || 0) }))
  const positive = (data.reduce((s, d) => s + d.clv, 0) / data.length) >= 0
  return (
    <ResponsiveContainer width="100%" height={160}>
      <AreaChart data={data}>
        <defs>
          <linearGradient id="clvGrad" x1="0" y1="0" x2="0" y2="1">
            <stop offset="5%"  stopColor={positive ? COLORS.green : COLORS.red} stopOpacity={0.3} />
            <stop offset="95%" stopColor={positive ? COLORS.green : COLORS.red} stopOpacity={0} />
          </linearGradient>
        </defs>
        <CartesianGrid strokeDasharray="3 3" stroke="#1f2937" />
        <XAxis dataKey="date" tick={{ fill: '#6b7280', fontSize: 10 }} />
        <YAxis tick={{ fill: '#6b7280', fontSize: 10 }} tickFormatter={v => `${v}%`} />
        <Tooltip
          contentStyle={{ background: '#111827', border: '1px solid #374151', borderRadius: 8 }}
          formatter={(v) => [`${parseFloat(v).toFixed(2)}%`, 'Avg CLV']}
        />
        <ReferenceLine y={0} stroke="#374151" />
        <Area type="monotone" dataKey="clv" stroke={positive ? COLORS.green : COLORS.red}
          strokeWidth={2} fill="url(#clvGrad)" dot={false} />
      </AreaChart>
    </ResponsiveContainer>
  )
}

function CLVPanel({ clvData }) {
  const overall  = clvData?.overall   || {}
  const bySport  = clvData?.by_sport  || []
  const daily    = clvData?.daily     || []
  const recent   = clvData?.recent    || []

  const avgClv   = parseFloat(overall.avg_clv || 0)
  const pctPos   = parseFloat(overall.pct_positive_clv || 0)
  const totalN   = parseInt(overall.total_with_clv || 0)

  return (
    <section id="clv" className="scroll-mt-24 space-y-4">
      <div className="bg-gray-900 rounded-xl border border-gray-800 p-5">
        <h2 className="font-semibold mb-1 flex items-center gap-2">
          <TrendingUp size={16} className="text-green-400" /> Closing Line Value (CLV)
          <span className="text-xs text-gray-500 font-normal ml-1">— are we beating the market?</span>
        </h2>
        <p className="text-xs text-gray-500 mb-4">
          Positive CLV = we bet at better odds than the closing line. Consistent +CLV confirms real edge
          regardless of short-term P&L swings. Target: &gt;0% overall.
        </p>

        {totalN === 0 ? (
          <EmptyState msg="No CLV data yet — bets settle and get closing odds automatically" icon={Clock} />
        ) : (
          <>
            <div className="grid grid-cols-2 md:grid-cols-4 gap-4 mb-5">
              <div className="bg-gray-800 rounded-lg p-4">
                <div className="text-xs text-gray-400 mb-1">Average CLV</div>
                <div className={`text-2xl font-bold font-mono ${avgClv >= 0 ? 'text-green-400' : 'text-red-400'}`}>
                  {avgClv >= 0 ? '+' : ''}{avgClv.toFixed(2)}%
                </div>
                <div className="text-xs text-gray-500 mt-1">
                  {avgClv > 2 ? '✓ Strong edge' : avgClv > 0 ? '~ Marginal edge' : '✗ No edge detected'}
                </div>
              </div>
              <div className="bg-gray-800 rounded-lg p-4">
                <div className="text-xs text-gray-400 mb-1">% Positive CLV</div>
                <div className={`text-2xl font-bold font-mono ${pctPos >= 50 ? 'text-green-400' : 'text-red-400'}`}>
                  {pctPos.toFixed(1)}%
                </div>
                <div className="text-xs text-gray-500 mt-1">{totalN} bets with closing line</div>
              </div>
              <div className="bg-gray-800 rounded-lg p-4">
                <div className="text-xs text-gray-400 mb-1">Median CLV</div>
                <div className={`text-2xl font-bold font-mono ${parseFloat(overall.median_clv || 0) >= 0 ? 'text-green-400' : 'text-red-400'}`}>
                  {parseFloat(overall.median_clv || 0) >= 0 ? '+' : ''}{parseFloat(overall.median_clv || 0).toFixed(2)}%
                </div>
                <div className="text-xs text-gray-500 mt-1">vs mean (outlier check)</div>
              </div>
              <div className="bg-gray-800 rounded-lg p-4">
                <div className="text-xs text-gray-400 mb-1">Closing Line Source</div>
                <div className="text-lg font-bold text-blue-400">Pinnacle</div>
                <div className="text-xs text-gray-500 mt-1">→ BF/Match → best available</div>
              </div>
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
              <div>
                <div className="text-xs text-gray-400 mb-2">Daily Average CLV</div>
                <CLVTrendChart daily={daily} />
              </div>
              <div>
                <div className="text-xs text-gray-400 mb-2">CLV by Sport</div>
                {bySport.length === 0 ? <EmptyState msg="No data" /> : (
                  <div className="space-y-2 mt-1">
                    {bySport.map(s => {
                      const clv = parseFloat(s.avg_clv || 0)
                      const barW = Math.min(Math.abs(clv) * 10, 100)
                      const sColor = SPORT_COLORS[s.sport] || COLORS.gray
                      return (
                        <div key={s.sport}>
                          <div className="flex items-center justify-between text-xs mb-1">
                            <span className="flex items-center gap-1.5">
                              <span className="w-1.5 h-1.5 rounded-full" style={{ background: sColor }} />
                              <span className="capitalize">{s.sport}</span>
                              <span className="text-gray-600">{s.n} bets</span>
                            </span>
                            <span className={`font-mono font-bold ${clv >= 0 ? 'text-green-400' : 'text-red-400'}`}>
                              {clv >= 0 ? '+' : ''}{clv.toFixed(2)}%
                            </span>
                          </div>
                          <div className="w-full h-1 bg-gray-800 rounded-full">
                            <div className={`h-1 rounded-full ${clv >= 0 ? 'bg-green-500' : 'bg-red-500'}`}
                              style={{ width: `${barW}%` }} />
                          </div>
                        </div>
                      )
                    })}
                  </div>
                )}
              </div>
            </div>
          </>
        )}
      </div>

      {/* Settled bets table with CLV */}
      <div className="bg-gray-900 rounded-xl border border-gray-800 p-5">
        <h3 className="text-sm font-semibold mb-3 flex items-center gap-2">
          <CheckCircle size={14} className="text-green-400" /> Recent Settled Bets
        </h3>
        {recent.length === 0 ? <EmptyState msg="No settled bets with CLV data yet" icon={Clock} /> : (
          <div className="overflow-x-auto">
            <table className="w-full text-xs">
              <thead>
                <tr className="text-gray-500 border-b border-gray-700">
                  <th className="px-3 py-2 text-left">Selection</th>
                  <th className="px-3 py-2 text-center">Bet @</th>
                  <th className="px-3 py-2 text-center">Close @</th>
                  <th className="px-3 py-2 text-center">CLV</th>
                  <th className="px-3 py-2 text-center">Result</th>
                  <th className="px-3 py-2 text-center">P&L</th>
                  <th className="px-3 py-2 text-center">Date</th>
                </tr>
              </thead>
              <tbody>
                {recent.map((b, i) => {
                  const clv = parseFloat(b.clv_pct || 0)
                  return (
                    <tr key={i} className="border-t border-gray-800 hover:bg-gray-800/30">
                      <td className="px-3 py-2">
                        <div className="font-medium text-gray-200">{b.selection}</div>
                        <div className="text-gray-600 flex items-center gap-1">
                          <span className="w-1.5 h-1.5 rounded-full" style={{ background: SPORT_COLORS[b.sport] || COLORS.gray }} />
                          {b.sport} · {b.market}
                        </div>
                      </td>
                      <td className="px-3 py-2 text-center font-mono text-yellow-300">{parseFloat(b.odds || 0).toFixed(2)}</td>
                      <td className="px-3 py-2 text-center font-mono text-gray-400">{parseFloat(b.closing_odds || 0).toFixed(2)}</td>
                      <td className={`px-3 py-2 text-center font-mono font-bold ${clv >= 0 ? 'text-green-400' : 'text-red-400'}`}>
                        {clv >= 0 ? '+' : ''}{clv.toFixed(2)}%
                      </td>
                      <td className="px-3 py-2 text-center"><Badge label={b.status} /></td>
                      <td className={`px-3 py-2 text-center font-mono font-bold ${parseFloat(b.pnl || 0) >= 0 ? 'text-green-400' : 'text-red-400'}`}>
                        {parseFloat(b.pnl || 0) >= 0 ? '+' : ''}{parseFloat(b.pnl || 0).toFixed(2)}u
                      </td>
                      <td className="px-3 py-2 text-center text-gray-600">{String(b.settled_at || '').slice(0, 10)}</td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </section>
  )
}


// ── Market Breakdown ──────────────────────────────────────────────────────────

function MarketBreakdown({ data }) {
  if (!data?.length) return <EmptyState msg="No settled bets yet" />
  return (
    <div className="space-y-2">
      {data.map((m, i) => {
        const roi = parseFloat(m.roi_pct || 0)
        const barW = Math.min(Math.abs(roi) * 4, 100)
        const clv = m.avg_clv != null ? parseFloat(m.avg_clv) : null
        return (
          <div key={i} className="py-2 border-t border-gray-800 first:border-0">
            <div className="flex items-center justify-between text-xs mb-1">
              <span className="flex items-center gap-2">
                <span className="capitalize font-medium text-gray-300">{m.market}</span>
                <span className="text-gray-600">{m.sport} · {m.bets}b</span>
              </span>
              <div className="flex items-center gap-3">
                {clv != null && (
                  <span className={`font-mono text-xs ${clv >= 0 ? 'text-green-500' : 'text-red-500'}`}>
                    CLV {clv >= 0 ? '+' : ''}{clv.toFixed(1)}%
                  </span>
                )}
                <span className={`font-mono font-bold ${roi >= 0 ? 'text-green-400' : 'text-red-400'}`}>
                  {roi >= 0 ? '+' : ''}{roi.toFixed(1)}% ROI
                </span>
              </div>
            </div>
            <div className="w-full h-1 bg-gray-800 rounded-full">
              <div className={`h-1 rounded-full ${roi >= 0 ? 'bg-green-500' : 'bg-red-500'}`}
                style={{ width: `${barW}%` }} />
            </div>
          </div>
        )
      })}
    </div>
  )
}

// ── Reset Modal ────────────────────────────────────────────────────────────────

function ResetModal({ onConfirm, onCancel }) {
  return (
    <div className="fixed inset-0 bg-black/70 backdrop-blur-sm flex items-center justify-center z-50">
      <div className="bg-gray-900 border border-gray-700 rounded-xl p-6 max-w-sm w-full mx-4 shadow-2xl">
        <div className="flex items-center gap-3 mb-4">
          <div className="w-10 h-10 rounded-full bg-red-500/20 flex items-center justify-center">
            <Trash2 size={18} className="text-red-400" />
          </div>
          <div>
            <h3 className="font-semibold text-white">Reset Dashboard</h3>
            <p className="text-xs text-gray-400">This cannot be undone</p>
          </div>
        </div>
        <p className="text-sm text-gray-300 mb-5">
          All paper bets, predictions, and trading history will be permanently deleted.
          The bankroll will reset to its starting value.
        </p>
        <div className="flex gap-3">
          <button onClick={onCancel}
            className="flex-1 px-4 py-2 bg-gray-800 hover:bg-gray-700 text-gray-300 rounded-lg text-sm transition-colors">
            Cancel
          </button>
          <button onClick={onConfirm}
            className="flex-1 px-4 py-2 bg-red-600 hover:bg-red-500 text-white rounded-lg text-sm font-medium transition-colors">
            Reset Everything
          </button>
        </div>
      </div>
    </div>
  )
}

// ── Trading Section ────────────────────────────────────────────────────────────

function WoMBar({ ratio }) {
  const capped = Math.min(ratio || 1, 5)
  const pct = (capped / 5) * 100
  const color = ratio >= 2.5 ? COLORS.green : ratio <= 0.4 ? COLORS.red : COLORS.yellow
  return (
    <div className="flex items-center gap-2">
      <div className="w-24 h-1.5 bg-gray-800 rounded-full overflow-hidden">
        <div className="h-full rounded-full transition-all" style={{ width: `${pct}%`, background: color }} />
      </div>
      <span className="text-xs font-mono" style={{ color }}>{(ratio || 0).toFixed(2)}x</span>
    </div>
  )
}

function TradingSection() {
  const status    = usePolling('/trading/status',   POLL_FAST)
  const positions = usePolling('/trading/positions', POLL_FAST)
  const trades    = usePolling('/trading/trades',    POLL_SLOW)
  const summary   = usePolling('/trading/summary',   POLL_SLOW)

  const st  = status.data    || {}
  const pos = positions.data?.positions || []
  const trd = trades.data?.trades       || []
  const sum = summary.data?.overall     || {}

  const handleStop = async () => {
    if (!confirm('Stop the active trading session and close all positions?')) return
    await triggerAction('/trading/stop')
    status.refetch()
  }

  return (
    <section id="trading" className="scroll-mt-24 space-y-4">

      {/* Status bar */}
      <div className="bg-gray-900 rounded-xl border border-gray-800 p-5">
        <div className="flex items-center justify-between mb-4">
          <h2 className="font-semibold flex items-center gap-2 text-blue-400">
            <Activity size={16} /> Exchange Trading
            {st.active && <span className="w-2 h-2 rounded-full bg-green-400 animate-pulse" />}
          </h2>
          <div className="flex items-center gap-3">
            <LiveDot lastUpdated={status.lastUpdated} />
            {st.active && (
              <button
                onClick={handleStop}
                className="px-3 py-1 bg-red-900/40 border border-red-700 text-red-300 rounded text-xs hover:bg-red-900/70"
              >
                Stop Session
              </button>
            )}
          </div>
        </div>

        <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
          <StatCard label="Session Status"
            value={!st.enabled ? 'Disabled' : st.active ? 'Active' : 'Idle'}
            sub={st.active ? `ID: ${st.session_id}` : st.enabled ? 'Waiting for next window' : 'Set TRADE_ENABLED=true'}
            icon={Activity}
            color={!st.enabled ? COLORS.gray : st.active ? COLORS.green : COLORS.yellow}
          />
          <StatCard label="Open Positions"
            value={st.open_positions ?? 0}
            sub="currently trading"
            icon={Target}
            color={COLORS.blue}
          />
          <StatCard label="Session Trades"
            value={st.trade_count ?? 0}
            sub="completed this session"
            icon={CheckCircle}
            color={COLORS.teal}
          />
          <StatCard label="Locked P&L"
            value={`£${fmt(st.locked_pnl_gbp ?? 0)}`}
            sub="confirmed locked profit"
            icon={TrendingUp}
            color={(st.locked_pnl_gbp ?? 0) >= 0 ? COLORS.green : COLORS.red}
            trend={st.locked_pnl_gbp}
          />
        </div>
      </div>

      {/* Summary stats */}
      <div className="bg-gray-900 rounded-xl border border-gray-800 p-5">
        <h3 className="text-sm font-medium text-gray-300 mb-4">30-Day Summary</h3>
        <div className="grid grid-cols-2 md:grid-cols-4 gap-4 mb-4">
          <div className="text-center">
            <div className="text-2xl font-bold text-white">{sum.total_trades ?? 0}</div>
            <div className="text-xs text-gray-500 mt-1">Total Trades</div>
          </div>
          <div className="text-center">
            <div className={`text-2xl font-bold ${pnlClass(sum.total_pnl)}`}>
              £{fmt(sum.total_pnl ?? 0)}
            </div>
            <div className="text-xs text-gray-500 mt-1">Total P&L</div>
          </div>
          <div className="text-center">
            <div className="text-2xl font-bold text-green-400">{sum.greened ?? 0}</div>
            <div className="text-xs text-gray-500 mt-1">Greened Up</div>
          </div>
          <div className="text-center">
            <div className="text-2xl font-bold text-red-400">{sum.stopped ?? 0}</div>
            <div className="text-xs text-gray-500 mt-1">Stopped Out</div>
          </div>
        </div>
      </div>

      {/* Open positions */}
      <div className="bg-gray-900 rounded-xl border border-gray-800 p-5">
        <h3 className="text-sm font-medium text-gray-300 mb-3 flex items-center gap-2">
          <Radio size={14} className="text-green-400" /> Open Positions ({pos.length})
        </h3>
        {pos.length === 0
          ? <EmptyState msg="No open positions — session idle or not running" icon={Activity} />
          : (
            <div className="overflow-x-auto">
              <table className="w-full text-sm">
                <thead>
                  <tr className="text-gray-400 text-xs border-b border-gray-800">
                    <th className="text-left px-3 py-2">Selection</th>
                    <th className="text-left px-3 py-2">Sport</th>
                    <th className="text-center px-3 py-2">Side</th>
                    <th className="text-center px-3 py-2">Entry @</th>
                    <th className="text-center px-3 py-2">Stake</th>
                    <th className="text-left px-3 py-2">WoM Signal</th>
                  </tr>
                </thead>
                <tbody>
                  {pos.map((p, i) => (
                    <tr key={i} className="border-b border-gray-800/50 hover:bg-gray-800/30">
                      <td className="px-3 py-2 font-medium text-white">{p.selection_name}</td>
                      <td className="px-3 py-2">
                        <span style={{ color: SPORT_COLORS[p.sport] || COLORS.gray }} className="text-xs font-medium">
                          {p.sport}
                        </span>
                      </td>
                      <td className="px-3 py-2 text-center">
                        <span className={`px-2 py-0.5 rounded text-xs font-medium ${
                          p.entry_side === 'BACK'
                            ? 'bg-blue-900/60 text-blue-300'
                            : 'bg-pink-900/60 text-pink-300'
                        }`}>
                          {p.entry_side}
                        </span>
                      </td>
                      <td className="px-3 py-2 text-center font-mono text-gray-200">
                        {fmt(p.entry_price, 3)}
                      </td>
                      <td className="px-3 py-2 text-center text-gray-300">£{fmt(p.entry_stake_gbp)}</td>
                      <td className="px-3 py-2">
                        <WoMBar ratio={p.wom_ratio} />
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
      </div>

      {/* Recent trades */}
      <div className="bg-gray-900 rounded-xl border border-gray-800 p-5">
        <h3 className="text-sm font-medium text-gray-300 mb-3">Recent Trades (7 days)</h3>
        {trd.length === 0
          ? <EmptyState msg="No completed trades yet" icon={BarChart2} />
          : (
            <div className="overflow-x-auto">
              <table className="w-full text-sm">
                <thead>
                  <tr className="text-gray-400 text-xs border-b border-gray-800">
                    <th className="text-left px-3 py-2">Selection</th>
                    <th className="text-center px-3 py-2">Entry</th>
                    <th className="text-center px-3 py-2">Exit</th>
                    <th className="text-center px-3 py-2">Outcome</th>
                    <th className="text-center px-3 py-2">P&L</th>
                    <th className="text-center px-3 py-2">WoM</th>
                  </tr>
                </thead>
                <tbody>
                  {trd.slice(0, 50).map((t, i) => (
                    <tr key={i} className="border-b border-gray-800/50 hover:bg-gray-800/30">
                      <td className="px-3 py-2">
                        <div className="font-medium text-white text-xs">{t.selection_name}</div>
                        <div className="text-gray-500 text-xs">{t.sport}</div>
                      </td>
                      <td className="px-3 py-2 text-center">
                        <span className={`text-xs font-mono ${t.entry_side === 'BACK' ? 'text-blue-300' : 'text-pink-300'}`}>
                          {t.entry_side} @{fmt(t.entry_price, 2)}
                        </span>
                      </td>
                      <td className="px-3 py-2 text-center">
                        {t.exit_price
                          ? <span className="text-xs font-mono text-gray-300">
                              {t.exit_side} @{fmt(t.exit_price, 2)}
                            </span>
                          : <span className="text-gray-600 text-xs">—</span>
                        }
                      </td>
                      <td className="px-3 py-2 text-center">
                        <span className={`px-2 py-0.5 rounded text-xs ${
                          t.outcome === 'greened'     ? 'bg-green-900/60 text-green-300' :
                          t.outcome === 'stopped'     ? 'bg-red-900/60 text-red-300' :
                          t.outcome === 'session_end' ? 'bg-yellow-900/60 text-yellow-300' :
                                                        'bg-gray-800 text-gray-400'
                        }`}>
                          {t.outcome}
                        </span>
                      </td>
                      <td className="px-3 py-2 text-center">
                        <span className={`font-mono text-xs ${pnlClass(t.locked_pnl_gbp)}`}>
                          {pnlStr(t.locked_pnl_gbp, '£')}
                        </span>
                      </td>
                      <td className="px-3 py-2 text-center">
                        <WoMBar ratio={t.wom_ratio} />
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
      </div>
    </section>
  )
}


// ── Global Filter Bar ──────────────────────────────────────────────────────────

function GlobalFilterBar({ days, setDays, sport, setSport, market, setMarket, league, setLeague, availSports, availMarkets, availLeagues }) {
  const dayOptions = [7, 30, 90, 180, 365]
  const marketLabel = m => m === 'h2h' ? 'H2H' : m === 'ou25' ? 'O/U 2.5' : m === 'ah' ? 'Asian HCP' : m === 'corners' ? 'Corners' : m
  const leagueLabel = l => l.replace('soccer_', '').replace(/_/g, ' ')
  return (
    <div className="bg-gray-900/80 border-b border-gray-800 px-6 py-2.5 flex flex-wrap items-center gap-x-5 gap-y-2">
      <div className="flex items-center gap-1.5">
        <span className="text-xs text-gray-500 font-medium uppercase tracking-wide">Period</span>
        {dayOptions.map(d => (
          <button key={d} onClick={() => setDays(d)}
            className={`px-2 py-0.5 rounded text-xs font-mono transition-colors ${days === d ? 'bg-blue-600 text-white' : 'text-gray-400 hover:text-white'}`}>
            {d}d
          </button>
        ))}
      </div>
      <div className="w-px h-4 bg-gray-700" />
      <div className="flex items-center gap-1.5">
        <span className="text-xs text-gray-500 font-medium uppercase tracking-wide">Sport</span>
        {['all', ...availSports].map(s => (
          <button key={s} onClick={() => setSport(s)}
            className={`px-2 py-0.5 rounded text-xs capitalize transition-colors ${sport === s ? 'bg-indigo-600 text-white' : 'text-gray-400 hover:text-white'}`}>
            {s}
          </button>
        ))}
      </div>
      {availMarkets.length > 0 && (
        <>
          <div className="w-px h-4 bg-gray-700" />
          <div className="flex items-center gap-1.5">
            <span className="text-xs text-gray-500 font-medium uppercase tracking-wide">Market</span>
            {['all', ...availMarkets].map(m => (
              <button key={m} onClick={() => setMarket(m)}
                className={`px-2 py-0.5 rounded text-xs uppercase transition-colors ${market === m ? 'bg-violet-600 text-white' : 'text-gray-400 hover:text-white'}`}>
                {m === 'all' ? 'all' : marketLabel(m)}
              </button>
            ))}
          </div>
        </>
      )}
      {availLeagues.length > 0 && (
        <>
          <div className="w-px h-4 bg-gray-700" />
          <div className="flex items-center gap-1.5">
            <span className="text-xs text-gray-500 font-medium uppercase tracking-wide">League</span>
            <select value={league} onChange={e => setLeague(e.target.value)}
              className="bg-gray-800 border border-gray-700 text-gray-300 text-xs rounded px-2 py-0.5 focus:outline-none focus:border-indigo-500 max-w-[200px]">
              <option value="all">All leagues</option>
              {availLeagues.map(l => (
                <option key={l} value={l}>{leagueLabel(l)}</option>
              ))}
            </select>
          </div>
        </>
      )}
      {(sport !== 'all' || market !== 'all' || league !== 'all') && (
        <div className="ml-auto flex items-center gap-1.5">
          {sport !== 'all' && <span className="px-2 py-0.5 bg-indigo-900/60 text-indigo-300 text-xs rounded-full capitalize">{sport}</span>}
          {market !== 'all' && <span className="px-2 py-0.5 bg-violet-900/60 text-violet-300 text-xs rounded-full">{marketLabel(market)}</span>}
          {league !== 'all' && <span className="px-2 py-0.5 bg-teal-900/60 text-teal-300 text-xs rounded-full">{leagueLabel(league)}</span>}
          <button onClick={() => { setSport('all'); setMarket('all'); setLeague('all') }}
            className="text-xs text-gray-500 hover:text-gray-200 underline ml-1">clear</button>
        </div>
      )}
    </div>
  )
}

// ── Main App ───────────────────────────────────────────────────────────────────

export default function App() {
  const [days, setDays]             = useState(90)
  const [sportFilter, setSport]     = useState('all')
  const [confFilter, setConf]       = useState('all')
  const [edgeFilter, setEdge]       = useState(0)
  const [approvedOnly, setApproved] = useState(false)
  const [globalSport, setGlobalSport]   = useState('all')
  const [globalMarket, setGlobalMarket] = useState('all')
  const [globalLeague, setGlobalLeague] = useState('all')
  const [showReset, setShowReset]   = useState(false)
  const [resetting, setResetting]   = useState(false)

  // Fast-polled
  const bankroll = usePolling('/paper/bankroll',     POLL_FAST)
  const openBets = usePolling('/paper/open-bets',    POLL_FAST)
  const allBets  = usePolling('/paper/bets',         POLL_SLOW)
  const tradeLog = usePolling('/paper/log?limit=50', POLL_FAST)

  // Slow-polled
  const gSport  = globalSport  !== 'all' ? `&sport=${globalSport}`   : ''
  const gMarket = globalMarket !== 'all' ? `&market=${globalMarket}` : ''
  const gLeague = globalLeague !== 'all' ? `&league=${globalLeague}` : ''
  const gParams = `${gSport}${gMarket}${gLeague}`
  const gDeps   = [days, globalSport, globalMarket, globalLeague]

  const pnl    = usePolling(`/stats/pnl?days=${days}${gParams}`, POLL_SLOW, gDeps)
  const model  = usePolling('/stats/model',              POLL_SLOW)
  const preds  = usePolling('/predictions?days=3&limit=100', POLL_SLOW)
  const today  = usePolling('/bets/today',               POLL_SLOW)
  const filterOpts = usePolling('/stats/filters', POLL_VERY_SLOW)

  // Very slow
  const backtest  = usePolling('/backtest/summary',       POLL_VERY_SLOW)
  const liveCalib = usePolling('/stats/live-calibration', POLL_VERY_SLOW)
  const clvStats  = usePolling(`/stats/clv?days=${days}${gParams}`,  POLL_SLOW, gDeps)
  const byMarket  = usePolling(`/stats/pnl/by-market?days=${days}${gParams}`, POLL_SLOW, gDeps)

  // Live trading (always poll — API returns live_enabled:false when off)
  const liveStatus = usePolling('/live/status', POLL_SLOW)
  const liveBets   = usePolling('/live/bets',   POLL_SLOW)
  const livePnl    = usePolling('/live/pnl',    POLL_SLOW)

  const liveEnabled = liveStatus.data?.live_enabled ?? liveStatus.data?.enabled ?? false

  // Stable refetch — no useCallback needed for click handlers
  const refetchAll = () => {
    bankroll.refetch(); openBets.refetch(); tradeLog.refetch()
    pnl.refetch(); model.refetch(); preds.refetch(); today.refetch()
    backtest.refetch(); liveCalib.refetch(); clvStats.refetch(); byMarket.refetch()
    liveStatus.refetch(); liveBets.refetch(); livePnl.refetch()
    filterOpts.refetch()
  }

  const handleReset = async () => {
    setResetting(true)
    try {
      await triggerAction('/paper/reset')
      setShowReset(false)
      setTimeout(refetchAll, 500)
    } finally {
      setResetting(false)
    }
  }

  const overall        = pnl.data?.overall          || {}
  const daily          = pnl.data?.daily            || []
  const bySport        = pnl.data?.by_sport         || []
  const byConf         = pnl.data?.by_confidence    || {}
  const modelLatest    = model.data?.latest          || []
  const historyBySport = model.data?.history_by_sport || {}
  const allPreds       = preds.data?.predictions    || []
  const todayBets      = today.data?.bets           || []
  const logEntries     = tradeLog.data?.log         || []

  const filteredPreds = allPreds.filter(p => {
    if (sportFilter !== 'all' && p.sport !== sportFilter) return false
    if (confFilter  !== 'all' && p.confidence !== confFilter) return false
    if (edgeFilter > 0 && parseFloat(p.value_edge || 0) < edgeFilter) return false
    if (approvedOnly && p.market_status !== 'approved') return false
    return true
  })

  const availSports  = filterOpts.data?.sports  || []
  const availMarkets = filterOpts.data?.markets || []
  const availLeagues = filterOpts.data?.leagues || []

  const totalPnl = parseFloat(overall.total_pnl || 0)
  const roi      = parseFloat(overall.roi_pct   || 0)
  const winRate  = (overall.won > 0 || overall.lost > 0)
    ? ((parseInt(overall.won || 0) / (parseInt(overall.won || 0) + parseInt(overall.lost || 0))) * 100).toFixed(1)
    : '—'

  // Live calibration data (avoid naming collision with overall)
  const calOverall = liveCalib.data?.overall    || []
  const calTotal   = liveCalib.data?.total_settled || 0

  return (
    <div className="min-h-screen bg-gray-950 text-gray-100">
      {showReset && <ResetModal onConfirm={handleReset} onCancel={() => setShowReset(false)} />}

      {/* Header */}
      <header className="border-b border-gray-800 px-6 py-3.5 flex items-center justify-between sticky top-0 bg-gray-950/95 backdrop-blur z-20">
        <div className="flex items-center gap-3">
          <div className="w-8 h-8 rounded-lg bg-blue-600 flex items-center justify-center shrink-0">
            <Zap size={16} className="text-white" />
          </div>
          <div>
            <h1 className="font-bold text-lg leading-tight">Sports Betting Model</h1>
            <p className="text-gray-500 text-xs">Soccer · Tennis · CS2 · Cricket · Value + Kelly · Paper trading</p>
          </div>
        </div>
        <div className="flex items-center gap-2 flex-wrap justify-end">
          {liveEnabled && (
            <span className="flex items-center gap-1.5 px-2.5 py-1 rounded-full bg-green-900/40 border border-green-700/60 text-green-400 text-xs font-medium">
              <span className="w-1.5 h-1.5 rounded-full bg-green-400 animate-pulse" /> LIVE
            </span>
          )}

          <a href={`http://${window.location.hostname}:5001`} target="_blank" rel="noreferrer"
            className="flex items-center gap-1.5 px-3 py-1.5 bg-gray-800 hover:bg-gray-700 rounded-lg text-sm transition-colors text-gray-300">
            <FlaskConical size={14} className="text-blue-400" /> MLflow
          </a>
          <button onClick={refetchAll}
            className="flex items-center gap-1.5 px-3 py-1.5 bg-gray-800 hover:bg-gray-700 rounded-lg text-sm transition-colors">
            <RefreshCw size={14} /> Refresh
          </button>
          <button onClick={() => setShowReset(true)}
            className="flex items-center gap-1.5 px-3 py-1.5 bg-red-900/30 hover:bg-red-900/60 border border-red-800/50 rounded-lg text-sm text-red-400 transition-colors">
            <Trash2 size={14} /> Reset
          </button>
        </div>
      </header>

      {/* Section nav */}
      <SectionNav liveEnabled={liveEnabled} />

      {/* Global Filters */}
      <GlobalFilterBar
        days={days} setDays={setDays}
        sport={globalSport}  setSport={setGlobalSport}
        market={globalMarket} setMarket={setGlobalMarket}
        league={globalLeague} setLeague={setGlobalLeague}
        availSports={availSports}
        availMarkets={availMarkets}
        availLeagues={availLeagues}
      />

      <main className="p-6 space-y-6 max-w-7xl mx-auto">

        {/* ── Overview ─────────────────────────────────────────── */}
        <section id="overview" className="scroll-mt-24 space-y-4">
          <BankrollCard bankroll={bankroll.data} lastUpdated={bankroll.lastUpdated} onAction={refetchAll} />

          <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
            <StatCard label="Cumulative P&L" tip={GLOSSARY.pnl}
              value={`${totalPnl >= 0 ? '+' : ''}${totalPnl.toFixed(2)}u`}
              sub={`${days}-day window`}
              icon={TrendingUp} color={totalPnl >= 0 ? COLORS.green : COLORS.red} />
            <StatCard label="ROI" tip={GLOSSARY.roi}
              value={`${roi >= 0 ? '+' : ''}${roi.toFixed(2)}%`}
              sub={`on ${parseFloat(overall.total_staked || 0).toFixed(1)}u staked`}
              icon={BarChart2} color={roi >= 0 ? COLORS.green : COLORS.red} trend={roi} />
            <StatCard label="Win Rate" tip={GLOSSARY.win_rate}
              value={winRate === '—' ? '—' : `${winRate}%`}
              sub={`${overall.won || 0}W / ${overall.lost || 0}L / ${overall.pending || 0} open`}
              icon={Target} color={COLORS.blue} />
            <StatCard
              label="Avg CLV" tip={GLOSSARY.clv}
              value={clvStats.data?.overall?.avg_clv != null
                ? `${parseFloat(clvStats.data.overall.avg_clv) >= 0 ? '+' : ''}${parseFloat(clvStats.data.overall.avg_clv).toFixed(2)}%`
                : '—'}
              sub={`${clvStats.data?.overall?.pct_positive_clv ?? '—'}% bets beat closing line`}
              icon={TrendingUp}
              color={parseFloat(clvStats.data?.overall?.avg_clv || 0) >= 0 ? COLORS.green : COLORS.red}
            />
          </div>
        </section>

        {/* Live trading — only rendered when enabled */}
        {liveEnabled && (
          <LiveTradingPanel
            status={liveStatus.data}
            bets={liveBets.data?.bets}
            pnlData={livePnl.data}
          />
        )}

        <section id="bets" className="scroll-mt-24 space-y-4">
          {/* ── Bets Ledger ────────────────────────────────── */}
          <div className="bg-gray-900 rounded-xl border border-gray-800 p-5">
            <h2 className="font-semibold mb-4 flex items-center gap-2">
              <Target size={16} className="text-blue-400" /> Bets Ledger
              <span className="ml-auto text-xs text-gray-500 font-normal">
                {allBets.data?.count || 0} bets · last {days}d
              </span>
            </h2>
            <BetsLedger bets={allBets.data?.bets} lastUpdated={allBets.lastUpdated} />
          </div>

          {/* P&L chart + Edge distribution */}
          <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
            <div className="lg:col-span-2 bg-gray-900 rounded-xl border border-gray-800 p-5">
              <h2 className="font-semibold mb-4 flex items-center gap-2">
                <TrendingUp size={16} className="text-green-400" /> P&L Over Time
              </h2>
              <PnLChart daily={daily} />
            </div>
            <div className="bg-gray-900 rounded-xl border border-gray-800 p-5">
              <h2 className="font-semibold mb-4 flex items-center gap-2">
                <Activity size={16} className="text-purple-400" /> Edge Distribution
              </h2>
              <EdgeDistChart predictions={allPreds} />
            </div>
          </div>

          {/* By sport + By confidence */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
            <div className="bg-gray-900 rounded-xl border border-gray-800 p-5">
              <h2 className="font-semibold mb-3 flex items-center gap-2">
                <Trophy size={16} className="text-blue-400" /> By Sport
              </h2>
              {bySport.length === 0
                ? <EmptyState msg="No settled bets yet" />
                : bySport.map(s => {
                  const roiN    = parseFloat(s.roi_pct)
                  const positive = roiN >= 0
                  const barW    = Math.min(Math.abs(roiN) * 5, 100)
                  const sColor  = SPORT_COLORS[s.sport] || COLORS.gray
                  return (
                    <div key={s.sport} className="py-2.5 border-t border-gray-800 first:border-0">
                      <div className="flex items-center justify-between mb-1">
                        <div className="flex items-center gap-2">
                          <span className="w-2 h-2 rounded-full shrink-0" style={{ background: sColor }} />
                          <span className="text-sm capitalize font-medium">{s.sport}</span>
                          <span className="text-xs text-gray-500">{s.bets} bets · {s.won}W · {s.bets > 0 ? Math.round(s.won / s.bets * 100) : 0}% WR</span>
                        </div>
                        <span className={`text-sm font-bold ${positive ? 'text-green-400' : 'text-red-400'}`}>
                          {positive ? '+' : ''}{roiN.toFixed(1)}%
                        </span>
                      </div>
                      <div className="w-full bg-gray-800 rounded-full h-1">
                        <div className={`h-1 rounded-full ${positive ? 'bg-green-500' : 'bg-red-500'}`}
                          style={{ width: `${barW}%` }} />
                      </div>
                    </div>
                  )
                })
              }
            </div>

            <div className="bg-gray-900 rounded-xl border border-gray-800 p-5">
              <h2 className="font-semibold mb-3 flex items-center gap-2">
                <CheckCircle size={16} className="text-green-400" /> By Confidence
              </h2>
              {Object.keys(byConf).length === 0
                ? <EmptyState msg="No settled bets yet" />
                : ['HIGH', 'MEDIUM', 'LOW'].filter(c => byConf[c]).map(conf => {
                  const s = byConf[conf]
                  return (
                    <div key={conf} className="flex items-center justify-between py-2.5 border-t border-gray-800 first:border-0">
                      <div className="flex items-center gap-2">
                        <Badge label={conf} />
                        <span className="text-xs text-gray-500">{s.bets} bets · {s.win_rate}% WR</span>
                      </div>
                      <span className={`text-sm font-bold ${s.roi_pct >= 0 ? 'text-green-400' : 'text-red-400'}`}>
                        {s.roi_pct >= 0 ? '+' : ''}{parseFloat(s.roi_pct).toFixed(1)}%
                      </span>
                    </div>
                  )
                })
              }
            </div>
          </div>

          {/* By market */}
          <div className="bg-gray-900 rounded-xl border border-gray-800 p-5">
            <h2 className="font-semibold mb-3 flex items-center gap-2">
              <BarChart2 size={16} className="text-teal-400" /> By Market
            </h2>
            <MarketBreakdown data={byMarket.data?.by_market} />
          </div>

        </section>

        <CLVPanel clvData={clvStats.data} />

        {/* ── Models ───────────────────────────────────────────── */}
        <section id="models" className="scroll-mt-24">
          <div className="bg-gray-900 rounded-xl border border-gray-800 p-5">
            <h2 className="font-semibold mb-4 flex items-center gap-2">
              <BarChart2 size={16} className="text-yellow-400" /> Model Performance
              <span className="text-xs text-gray-500 font-normal ml-1">click a model to inspect</span>
            </h2>
            <ModelKPISection modelData={modelLatest} historyBySport={historyBySport} />
          </div>
        </section>

        {/* ── Backtest ─────────────────────────────────────────── */}
        <section id="backtest" className="scroll-mt-24">
          <BacktestSection data={backtest.data} />

          {/* Live calibration */}
          <div className="mt-4 bg-gray-900 rounded-xl border border-gray-800 p-5">
            <div className="flex items-center justify-between mb-1">
              <h2 className="font-semibold flex items-center gap-2">
                <FlaskConical size={16} className="text-purple-400" /> Live Prediction Calibration
              </h2>
              {calTotal > 0 && <span className="text-xs text-gray-500">{calTotal.toLocaleString()} settled bets</span>}
            </div>
            {calTotal === 0 ? (
              <p className="text-xs text-gray-500 mt-1">No settled bets yet — chart appears once predictions settle.</p>
            ) : (
              <>
                <p className="text-xs text-gray-600 mb-3">
                  Purple = actual win rate · Dashed = perfect calibration · Stay near dashed = trustworthy predictions.
                </p>
                <ResponsiveContainer width="100%" height={180}>
                  <LineChart
                    data={calOverall.map(d => ({
                      bucket:    `${Math.round(d.prob_bucket * 100)}%`,
                      predicted: Math.round(d.prob_bucket * 100),
                      actual:    d.actual_win_rate != null ? Math.round(d.actual_win_rate * 100) : null,
                    }))}
                    margin={{ top: 4, right: 20, bottom: 4, left: 0 }}
                  >
                    <CartesianGrid strokeDasharray="3 3" stroke="#1f2937" />
                    <XAxis dataKey="bucket" tick={{ fill: '#6b7280', fontSize: 10 }} />
                    <YAxis domain={[0, 100]} tick={{ fill: '#6b7280', fontSize: 10 }}
                      tickFormatter={v => `${v}%`} width={32} />
                    <Tooltip
                      contentStyle={{ background: '#111827', border: '1px solid #374151', borderRadius: 6 }}
                      formatter={(val, name) => [`${val}%`, name === 'actual' ? 'Actual win rate' : 'Perfect calib.']}
                    />
                    <Line type="monotone" dataKey="predicted" stroke="#374151"
                      strokeDasharray="5 3" dot={false} strokeWidth={1} />
                    <Line type="monotone" dataKey="actual" stroke={COLORS.purple}
                      strokeWidth={2} dot={{ r: 4, fill: COLORS.purple }} connectNulls={false} />
                  </LineChart>
                </ResponsiveContainer>
              </>
            )}
          </div>
        </section>

        {/* ── Trading ──────────────────────────────────────────── */}
        <TradingSection />

        {/* ── Predictions ──────────────────────────────────────── */}
        <section id="predictions" className="scroll-mt-24 space-y-4">
          {/* Today's Value Bets */}
          <div className="bg-gray-900 rounded-xl border border-gray-800 p-5">
            <h2 className="font-semibold mb-4 flex items-center gap-2 text-green-400">
              <Zap size={16} /> Today's Value Bets
              <span className="ml-2 text-xs font-normal text-gray-500">{today.data?.date}</span>
              <span className="ml-auto text-xs font-normal text-gray-500">
                {todayBets.length} found · {todayBets.filter(b => b.confidence === 'HIGH').length} HIGH
              </span>
            </h2>
            {todayBets.length === 0 ? (
              <EmptyState msg="No value bets today — models run at 05:00 UTC. Use Place Bets to trigger now." icon={Zap} />
            ) : (
              <div className="overflow-x-auto">
                <table className="w-full text-sm">
                  <thead>
                    <tr className="text-gray-400 text-xs border-b border-gray-800">
                      <th className="text-left px-4 py-2">Match</th>
                      <th className="text-left px-4 py-2">Bet</th>
                      <th title={GLOSSARY.edge} className="text-center px-4 py-2">Edge</th>
                      <th title={GLOSSARY.confidence} className="text-center px-4 py-2">Confidence</th>
                      <th title={GLOSSARY.kelly} className="text-center px-4 py-2">Kelly Stake</th>
                    </tr>
                  </thead>
                  <tbody>
                    {todayBets.map((p, i) => <PredictionRow key={i} p={p} />)}
                  </tbody>
                </table>
              </div>
            )}
          </div>

          {/* All Predictions */}
          <div className="bg-gray-900 rounded-xl border border-gray-800 p-5">
            <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
              <h2 className="font-semibold flex items-center gap-2">
                <Target size={16} className="text-blue-400" /> All Predictions
                <span className="text-gray-500 text-sm font-normal">{filteredPreds.length} results</span>
              </h2>
              <div className="flex items-center gap-2 flex-wrap">
                {['all', 'soccer', 'tennis', 'cs2', 'mma'].map(s => (
                  <FilterBtn key={s} label={s} active={sportFilter === s} onClick={() => setSport(s)} />
                ))}
                <div className="w-px h-4 bg-gray-700" />
                {['all', 'HIGH', 'MEDIUM'].map(c => (
                  <FilterBtn key={c} label={c} active={confFilter === c} onClick={() => setConf(c)} />
                ))}
                <div className="w-px h-4 bg-gray-700" />
                {[{ label: 'any edge', val: 0 }, { label: '>5%', val: 0.05 }, { label: '>7%', val: 0.07 }].map(({ label, val }) => (
                  <FilterBtn key={label} label={label} active={edgeFilter === val} onClick={() => setEdge(val)} />
                ))}
                <div className="w-px h-4 bg-gray-700" />
                <FilterBtn label="approved only" active={approvedOnly} onClick={() => setApproved(v => !v)} />
              </div>
            </div>

            {preds.loading && <Spinner />}
            {!preds.loading && filteredPreds.length === 0 && (
              <EmptyState msg="No predictions match your filters." />
            )}
            {filteredPreds.length > 0 && (
              <div className="overflow-x-auto">
                <table className="w-full text-sm">
                  <thead>
                    <tr className="text-gray-400 text-xs border-b border-gray-800">
                      <th className="text-left px-4 py-2">Match</th>
                      <th className="text-left px-4 py-2">Selection</th>
                      <th title={GLOSSARY.edge} className="text-center px-4 py-2">Value Edge</th>
                      <th title={GLOSSARY.confidence} className="text-center px-4 py-2">Confidence</th>
                      <th title={GLOSSARY.kelly} className="text-center px-4 py-2">Kelly Stake</th>
                    </tr>
                  </thead>
                  <tbody>
                    {filteredPreds.map((p, i) => <PredictionRow key={i} p={p} />)}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </section>

        <div className="text-center text-gray-600 text-xs pb-4">
          Sports Betting Model · Soccer · Tennis · CS2 · Cricket · XGBoost + Isotonic Calibration ·
          Fractional Kelly (25%) · Auto-refresh 20s
          <br />Paper trading only — verify all bets before placing real money
        </div>
      </main>
    </div>
  )
}

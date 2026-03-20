/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  theme: {
    extend: {
      fontFamily: {
        sans: ['Inter', 'system-ui', 'sans-serif'],
      },
      colors: {
        primary: {
          50:  '#eff6ff',
          100: '#dbeafe',
          200: '#bfdbfe',
          300: '#93c5fd',
          400: '#60a5fa',
          500: '#3b82f6',
          600: '#2563eb',
          700: '#1d4ed8',
          800: '#1e40af',
          900: '#1e3a8a',
        },
        medical: {
          bg:      '#0a0f1e',
          surface: '#0f172a',
          card:    '#1e293b',
          border:  '#334155',
          muted:   '#64748b',
          text:    '#e2e8f0',
          subtle:  '#94a3b8',
        },
        glaucoma: '#ef4444',
        normal:   '#22c55e',
        warning:  '#f59e0b',
        accent:   '#38bdf8',
      },
      backdropBlur: {
        xs: '2px',
      },
      animation: {
        'pulse-slow': 'pulse 3s cubic-bezier(0.4, 0, 0.6, 1) infinite',
        'spin-slow':  'spin 3s linear infinite',
        'glow':       'glow 2s ease-in-out infinite alternate',
      },
      keyframes: {
        glow: {
          '0%':   { boxShadow: '0 0 5px rgba(99,102,241,0.3)' },
          '100%': { boxShadow: '0 0 20px rgba(99,102,241,0.6), 0 0 40px rgba(99,102,241,0.2)' },
        },
      },
      boxShadow: {
        'card':   '0 4px 24px rgba(0,0,0,0.4)',
        'glow-blue': '0 0 20px rgba(59,130,246,0.4)',
        'glow-red':  '0 0 20px rgba(239,68,68,0.4)',
        'glow-green': '0 0 20px rgba(34,197,94,0.4)',
      },
    },
  },
  plugins: [],
}

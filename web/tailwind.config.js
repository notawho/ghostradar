/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,ts,jsx,tsx}"],
  theme: {
    extend: {
      fontFamily: {
        sans: ["Inter", "ui-sans-serif", "system-ui", "sans-serif"],
        mono: ["JetBrains Mono", "ui-monospace", "SFMono-Regular", "monospace"],
      },
      colors: {
        radar: {
          bg: "#05080f",
          panel: "#0b111e",
          card: "#11192a",
          border: "#1e293b",
          ct: "#38bdf8",
          t: "#f59e0b",
        },
      },
    },
  },
  plugins: [],
};

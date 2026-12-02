import type { Metadata } from 'next';

export const metadata: Metadata = {
  title: 'Жива Історія — розмова з історичною постаттю',
  description: 'Реалтайм AI-діалог з українськими історичними постатями',
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="uk">
      <body style={{ margin: 0, padding: 0, background: '#1a0f00' }}>
        {children}
      </body>
    </html>
  );
}

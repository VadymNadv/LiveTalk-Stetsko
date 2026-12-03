import type { Metadata } from 'next';
import '@fontsource/old-standard-tt/400.css';
import '@fontsource/old-standard-tt/400-italic.css';
import '@fontsource/old-standard-tt/700.css';
import '@fontsource/pt-mono/400.css';
import './globals.css';

export const metadata: Metadata = {
  title: 'Жива історія — розмова з історичною постаттю',
  description: 'Розмова з цифровою реконструкцією історичної постаті в музеї',
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="uk">
      <body>{children}</body>
    </html>
  );
}

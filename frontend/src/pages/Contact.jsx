export default function Contact() {
  return (
    <section className="max-w-xl mx-auto px-4 py-12">
      <h1 className="text-3xl font-extrabold text-navy-900">Contact an agent</h1>
      <p className="mt-3 text-slate-600 leading-relaxed">
        Ready to buy or sell? Find current listings and property agents in Karachi on Zameen.com.
      </p>
      <a
        href="https://www.zameen.com"
        target="_blank"
        rel="noopener noreferrer"
        className="mt-6 inline-block rounded-xl bg-gold-500 hover:bg-gold-600 px-5 py-2.5 text-sm font-bold text-navy-950"
      >
        Visit Zameen.com
      </a>
      <p className="mt-6 text-sm text-slate-500">
        This website is not connected with Zameen.com. Check an agent’s details before making any payment.
      </p>
    </section>
  );
}

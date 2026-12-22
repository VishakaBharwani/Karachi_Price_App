const TIPS = [
  ["Check the papers", "Ask for the title documents and have them verified with the relevant authority before paying any token money."],
  ["Visit more than once", "See the area at different times of day. Ask neighbours about water, gas, electricity and drainage."],
  ["Compare similar homes", "Look at several homes of the same size in the same area before you decide on an offer."],
  ["Count the extra costs", "Keep money aside for transfer fees, taxes, agent commission and repairs."],
];

export default function About() {
  return (
    <section className="max-w-3xl mx-auto px-4 py-12">
      <h1 className="text-3xl font-extrabold text-navy-900">About this website</h1>
      <p className="mt-4 text-slate-600 leading-relaxed">
        This website helps you get a rough idea of house and flat prices in Karachi.
        Choose an area, size and number of rooms to see an estimated asking price.
      </p>
      <p className="mt-3 text-slate-600 leading-relaxed">
        The estimates come from 2018–19 sale listings, so current prices may be very different.
        Condition, age of the building, floor and exact street are not included.
      </p>
      <h2 className="mt-10 text-xl font-extrabold text-navy-900">Before you buy</h2>
      <div className="mt-4 grid gap-4 sm:grid-cols-2">
        {TIPS.map(([title, text]) => (
          <div key={title} className="bg-white rounded-2xl border border-slate-200 p-5">
            <h3 className="font-bold text-navy-900">{title}</h3>
            <p className="mt-1.5 text-sm text-slate-600">{text}</p>
          </div>
        ))}
      </div>
    </section>
  );
}
